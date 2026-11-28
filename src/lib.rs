#![no_std]

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

use core::arch::wasm32::*;

const MAX_TEXT: usize = 1_900_544; // 1.8125 MiB per input text (> 1.75 MiB, covers full LINES_MAX=40,000 CRLF tail)
const MAX_OUT: usize = 1_835_008;  // 1.75 MiB shared hot arena + output patch buffer
const MAX_LINES: usize = 50000;
const HT_SIZE: usize = 65536;
const HT_MASK: usize = HT_SIZE - 1;
const MAX_EDITS: usize = 8192;
const V_OFFSET: isize = (MAX_EDITS + 4) as isize;
const ARENA_STATES: usize = 655_360;
const EXT_STATES: usize = 3_145_728;
const CONTEXT: usize = 3;

#[repr(C, align(16))]
struct AlignedArena([u8; MAX_OUT]);

static mut OLD_BUF: [u8; MAX_TEXT] = [0; MAX_TEXT];
static mut NEW_BUF: [u8; MAX_TEXT] = [0; MAX_TEXT];
static mut ARENA: AlignedArena = AlignedArena([0; MAX_OUT]);

static mut OLD_OFFS: [u32; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut NEW_OFFS: [u32; MAX_LINES + 4] = [0; MAX_LINES + 4];

static mut OLD_ID: [u16; MAX_LINES + 8] = [0; MAX_LINES + 8];
static mut NEW_ID: [u16; MAX_LINES + 8] = [0; MAX_LINES + 8];
static mut P_OLD: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut P_NEW: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];

static mut UNIQ_OLD: [u32; (MAX_LINES + 35) / 32] = [0; (MAX_LINES + 35) / 32];
static mut OLD_LAST_NEW1: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut NEW_LAST_OLD1: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut SEG_SEEN_N: [u16; MAX_LINES + 8] = [0; MAX_LINES + 8];
static mut SEG_SEEN_O: [u16; MAX_LINES + 8] = [0; MAX_LINES + 8];
static mut LOC_PO: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut LOC_PN: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut SEG_GEN: u16 = 1;
static mut EXT_TRACE_BASE: usize = 0;

static mut ANC_X: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut ANC_Y: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut LIS_SEQ: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];

static mut RUN_KIND: [u8; 32768] = [0; 32768];
static mut RUN_CNT: [u16; 32768] = [0; 32768];

static mut CHG_O: [u16; 16384] = [0; 16384];
static mut CHG_P: [u16; 16384] = [0; 16384];
static mut CHG_DELS: [u16; 16384] = [0; 16384];
static mut CHG_INS: [u16; 16384] = [0; 16384];
static mut HUNK_START: [u16; 16384] = [0; 16384];

#[no_mangle]
pub unsafe extern "C" fn get_old_ptr() -> *mut u8 {
    &raw mut OLD_BUF as *mut u8
}

#[no_mangle]
pub unsafe extern "C" fn get_new_ptr() -> *mut u8 {
    &raw mut NEW_BUF as *mut u8
}

#[no_mangle]
pub unsafe extern "C" fn get_out_ptr() -> *mut u8 {
    (&raw mut ARENA.0) as *mut u8
}

#[inline(always)]
fn slice_eq(a: &[u8], b: &[u8]) -> bool {
    let n = a.len();
    if n != b.len() {
        return false;
    }
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    unsafe {
        while i + 16 <= n {
            let va = v128_load(pa.add(i) as *const v128);
            let vb = v128_load(pb.add(i) as *const v128);
            if u8x16_bitmask(u8x16_eq(va, vb)) != 0xffff {
                return false;
            }
            i += 16;
        }
        while i + 8 <= n {
            if (pa.add(i) as *const u64).read_unaligned() != (pb.add(i) as *const u64).read_unaligned() {
                return false;
            }
            i += 8;
        }
        while i < n {
            if *pa.add(i) != *pb.add(i) {
                return false;
            }
            i += 1;
        }
    }
    true
}

#[inline(always)]
fn hash_bytes(s: &[u8]) -> u32 {
    let n = s.len();
    let p = s.as_ptr();
    let mut h: u64 = (n as u64).wrapping_mul(0x9e3779b97f4a7c15);
    let mut i = 0usize;
    unsafe {
        while i + 8 <= n {
            let w = (p.add(i) as *const u64).read_unaligned();
            h = (h ^ w).wrapping_mul(0xbf58476d1ce4e5b9);
            i += 8;
        }
        if i + 4 <= n {
            let w = (p.add(i) as *const u32).read_unaligned() as u64;
            h = (h ^ w).wrapping_mul(0x94d049bb133111eb);
            i += 4;
        }
        let mut tail: u64 = 0;
        let mut sh = 0u32;
        while i < n {
            tail |= (*p.add(i) as u64) << sh;
            sh += 8;
            i += 1;
        }
        if sh > 0 {
            h = (h ^ tail).wrapping_mul(0x9e3779b97f4a7c15);
        }
    }
    h ^= h >> 32;
    (h as u32) | 1
}

fn tokenize_simd(buf: &[u8], offs: &mut [u32]) -> usize {
    offs[0] = 0;
    let len = buf.len();
    if len == 0 {
        return 0;
    }
    let mut count = 0usize;
    let ptr = buf.as_ptr();
    let nl = u8x16_splat(b'\n');
    let mut i = 0usize;
    unsafe {
        while i + 16 <= len {
            let v = v128_load(ptr.add(i) as *const v128);
            let mut mask = u8x16_bitmask(u8x16_eq(v, nl)) as u32;
            while mask != 0 {
                let tz = mask.trailing_zeros() as usize;
                if count + 1 >= MAX_LINES {
                    return MAX_LINES;
                }
                count += 1;
                offs[count] = (i + tz + 1) as u32;
                mask &= mask - 1;
            }
            i += 16;
        }
    }
    while i < len {
        if buf[i] == b'\n' {
            if count + 1 >= MAX_LINES {
                return MAX_LINES;
            }
            count += 1;
            offs[count] = (i + 1) as u32;
        }
        i += 1;
    }
    if (offs[count] as usize) < len {
        if count + 1 >= MAX_LINES {
            return MAX_LINES;
        }
        count += 1;
        offs[count] = len as u32;
    }
    count
}

#[inline(always)]
fn write_u32_ascii(out: &mut [u8], mut at: usize, mut v: usize) -> usize {
    if v == 0 {
        out[at] = b'0';
        return at + 1;
    }
    let mut tmp = [0u8; 16];
    let mut k = 0usize;
    while v > 0 {
        tmp[k] = b'0' + (v % 10) as u8;
        v /= 10;
        k += 1;
    }
    while k > 0 {
        k -= 1;
        out[at] = tmp[k];
        at += 1;
    }
    at
}

#[inline(always)]
fn write_patch_line(out: &mut [u8], mut at: usize, op: u8, line: &[u8]) -> usize {
    out[at] = op;
    at += 1;
    let n = line.len();
    out[at..at + n].copy_from_slice(line);
    at += n;
    if n == 0 || line[n - 1] != b'\n' {
        out[at] = b'\n';
        out[at + 1] = b'%';
        out[at + 2] = b'\n';
        at += 3;
    }
    at
}

fn small_gap_edits(a: &[u16], b: &[u16]) -> usize {
    let mut p = 0usize;
    let na = a.len();
    let nb = b.len();
    while p < na && p < nb && a[p] == b[p] {
        p += 1;
    }
    let mut s = 0usize;
    while s < na - p && s < nb - p && a[na - 1 - s] == b[nb - 1 - s] {
        s += 1;
    }
    let a = &a[p..na - s];
    let b = &b[p..nb - s];
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return n + m;
    }
    let max_d = n + m;
    if max_d > 256 {
        return max_d;
    }
    let off = (max_d + 2) as isize;
    let mut v = [-1i16; 520];
    let mut x0 = 0usize;
    while x0 < n && x0 < m && a[x0] == b[x0] {
        x0 += 1;
    }
    if x0 >= n && x0 >= m {
        return 0;
    }
    v[off as usize] = x0 as i16;
    for d in 1..=max_d {
        let di = d as isize;
        let mut k = -di;
        while k <= di {
            let rx = v[(off + k - 1) as usize];
            let ax = v[(off + k + 1) as usize];
            let dx = if rx >= 0 && (rx as usize) < n { rx + 1 } else { -1 };
            let ix = if ax >= 0 && (ax as isize - k) <= (m as isize) { ax } else { -1 };
            if dx < 0 && ix < 0 {
                v[(off + k) as usize] = -1;
            } else {
                let mut x = (if dx >= ix { dx } else { ix }) as usize;
                let mut y = (x as isize - k) as usize;
                while x < n && y < m && a[x] == b[y] {
                    x += 1;
                    y += 1;
                }
                if x >= n && y >= m {
                    return d;
                }
                v[(off + k) as usize] = x as i16;
            }
            k += 2;
        }
    }
    max_d
}

#[inline(always)]
fn push_run(run_kind: &mut [u8], run_cnt: &mut [u16], n_runs: &mut usize, kind: u8, cnt: u16) -> bool {
    if cnt == 0 {
        return true;
    }
    if *n_runs > 0 && run_kind[*n_runs - 1] == kind {
        run_cnt[*n_runs - 1] = run_cnt[*n_runs - 1].saturating_add(cnt);
        return true;
    }
    if *n_runs >= 32764 {
        return false;
    }
    run_kind[*n_runs] = kind;
    run_cnt[*n_runs] = cnt;
    *n_runs += 1;
    true
}

unsafe fn solve_myers_segment(
    o_base: usize,
    o_end: usize,
    n_base: usize,
    n_end: usize,
    u_bound: usize,
    n_runs: &mut usize,
) -> bool {
    let old_id = &*(&raw const OLD_ID);
    let new_id = &*(&raw const NEW_ID);
    let seg_seen_n = &mut *(&raw mut SEG_SEEN_N);
    let seg_seen_o = &mut *(&raw mut SEG_SEEN_O);
    let run_kind = &mut *(&raw mut RUN_KIND);
    let run_cnt = &mut *(&raw mut RUN_CNT);

    let mut sb_o = o_base;
    let mut sb_n = n_base;
    while sb_o < o_end && sb_n < n_end && old_id[sb_o] == new_id[sb_n] {
        sb_o += 1;
        sb_n += 1;
    }
    let seg_pre = sb_o - o_base;
    if seg_pre > 0 && !push_run(run_kind, run_cnt, n_runs, 0, seg_pre as u16) {
        return false;
    }

    let sn = o_end - sb_o;
    let sm = n_end - sb_n;
    if sn == 0 && sm == 0 {
        return true;
    }
    if sn == 0 {
        return push_run(run_kind, run_cnt, n_runs, 2, sm as u16);
    }
    if sm == 0 {
        return push_run(run_kind, run_cnt, n_runs, 1, sn as u16);
    }

    let cap_d = core::cmp::min(u_bound, sn + sm);
    if cap_d >= MAX_EDITS {
        return false;
    }

    // Partition shared ARENA (1,835,008 bytes) with 16-byte alignment:
    // [0 .. 65600]:         v: [i32; 16400]
    // [65600 .. 98432]:     d_k_min: [i32; 8208]
    // [98432 .. 131264]:    d_state_off: [u32; 8208]
    // [131264 .. 213184]:   trace_del: [u32; 20480]  (655,360 states)
    // [213184 .. 1523904]:  trace_x: [u16; 655360]
    // Overflow (> 655,360 states) dynamically grows WASM memory once on demand (zero cold pages otherwise).
    let arena_ptr = (&raw mut ARENA.0) as *mut u8;
    let v = core::slice::from_raw_parts_mut(arena_ptr as *mut i32, 16400);
    let d_k_min = core::slice::from_raw_parts_mut(arena_ptr.add(65600) as *mut i32, 8208);
    let d_state_off = core::slice::from_raw_parts_mut(arena_ptr.add(98432) as *mut u32, 8208);
    let mut trace_del_ptr = arena_ptr.add(131264) as *mut u32;
    let mut trace_x_ptr = arena_ptr.add(213184) as *mut u16;
    let mut trace_cap = ARENA_STATES;
    let loc_po = &mut *(&raw mut LOC_PO);
    let loc_pn = &mut *(&raw mut LOC_PN);

    v[V_OFFSET as usize] = 0;
    let mut prev_k_min: isize = 0;
    let mut prev_k_max: isize = 0;
    let mut state_cursor: usize = 0;

    let mut final_d: usize = 0;
    let mut final_k: isize = 0;

    // Compute exact segment-local dead suffix counts for tight admissible A* pruning!
    SEG_GEN = SEG_GEN.wrapping_add(1);
    if SEG_GEN == 0 {
        seg_seen_n.fill(0);
        seg_seen_o.fill(0);
        SEG_GEN = 1;
    }
    let gen = SEG_GEN;
    for j in sb_n..n_end {
        let id = new_id[j];
        if id != u16::MAX {
            seg_seen_n[id as usize] = gen;
        }
    }
    for i in sb_o..o_end {
        let id = old_id[i];
        if id != 0 {
            seg_seen_o[id as usize] = gen;
        }
    }
    loc_po[sn] = 0;
    for x in (0..sn).rev() {
        let id = old_id[sb_o + x];
        let dead = id == 0 || seg_seen_n[id as usize] != gen;
        loc_po[x] = loc_po[x + 1] + (dead as u16);
    }
    loc_pn[sm] = 0;
    for y in (0..sm).rev() {
        let id = new_id[sb_n + y];
        let dead = id == u16::MAX || seg_seen_o[id as usize] != gen;
        loc_pn[y] = loc_pn[y + 1] + (dead as u16);
    }

    let old_ptr = old_id.as_ptr().add(sb_o);
    let new_ptr = new_id.as_ptr().add(sb_n);
    let parity_target = (sn + sm) & 1;

    'search: for d in 1..=cap_d {
        let search_k_min = prev_k_min - 1;
        let search_k_max = prev_k_max + 1;
        let num_k = (((search_k_max - search_k_min) >> 1) + 1) as usize;
        let aligned_k = (num_k + 31) & !31;
        if state_cursor + aligned_k > trace_cap {
            if trace_cap == ARENA_STATES {
                if EXT_TRACE_BASE == 0 {
                    // 102 pages = 6,684,672 bytes: [0..393216] trace_del (98,304 u32s), [393216..6684672] trace_x (3,145,728 u16s)
                    let cur_pages = memory_size(0);
                    if memory_grow(0, 102) == usize::MAX {
                        return false;
                    }
                    EXT_TRACE_BASE = cur_pages * 65536;
                }
                let new_del_ptr = EXT_TRACE_BASE as *mut u32;
                let new_x_ptr = (EXT_TRACE_BASE + 393216) as *mut u16;
                core::ptr::copy_nonoverlapping(trace_del_ptr, new_del_ptr, state_cursor >> 5);
                core::ptr::copy_nonoverlapping(trace_x_ptr, new_x_ptr, state_cursor);
                trace_del_ptr = new_del_ptr;
                trace_x_ptr = new_x_ptr;
                trace_cap = EXT_STATES;
            }
            if state_cursor + aligned_k > trace_cap {
                return false;
            }
        }

        d_k_min[d] = search_k_min as i32;
        d_state_off[d] = state_cursor as u32;
        let word_start = state_cursor >> 5;
        let word_cnt = aligned_k >> 5;
        for w in 0..word_cnt {
            *trace_del_ptr.add(word_start + w) = 0;
        }

        let mut next_k_min = isize::MAX;
        let mut next_k_max = isize::MIN;

        let mut k = search_k_min;
        let mut step_idx = 0usize;
        while k <= search_k_max {
            let km1 = k - 1;
            let kp1 = k + 1;
            let rx = if km1 >= prev_k_min && km1 <= prev_k_max {
                v[(V_OFFSET + km1) as usize]
            } else {
                -1
            };
            let ax = if kp1 >= prev_k_min && kp1 <= prev_k_max {
                v[(V_OFFSET + kp1) as usize]
            } else {
                -1
            };

            let del_x = if rx >= 0 && (rx as usize) < sn { rx + 1 } else { -1 };
            let ins_x = if ax >= 0 && (ax as isize - k) <= (sm as isize) { ax } else { -1 };

            if del_x < 0 && ins_x < 0 {
                v[(V_OFFSET + k) as usize] = -1;
            } else {
                let took_del = del_x >= ins_x;
                let start_x = (if took_del { del_x } else { ins_x }) as usize;
                let start_y = (start_x as isize - k) as usize;

                let po = loc_po[start_x] as isize;
                let pn = loc_pn[start_y] as isize;
                let mo = (sn - start_x) as isize - po;
                let mn = (sm - start_y) as isize - pn;
                let mut h = (po + pn + (mo - mn).abs()) as usize;
                if ((d + h) & 1) != parity_target {
                    h += 1;
                }

                if d + h > cap_d {
                    v[(V_OFFSET + k) as usize] = -1;
                } else {
                    let sidx = state_cursor + step_idx;
                    *trace_x_ptr.add(sidx) = start_x as u16;
                    if took_del {
                        *trace_del_ptr.add(sidx >> 5) |= 1u32 << (sidx & 31);
                    }

                    let mut x = start_x;
                    let mut y = start_y;
                    // 4 lines per u64 load!
                    while x + 4 <= sn && y + 4 <= sm {
                        let wa = (old_ptr.add(x) as *const u64).read_unaligned();
                        let wb = (new_ptr.add(y) as *const u64).read_unaligned();
                        if wa != wb {
                            break;
                        }
                        x += 4;
                        y += 4;
                    }
                    while x < sn && y < sm && *old_ptr.add(x) == *new_ptr.add(y) {
                        x += 1;
                        y += 1;
                    }

                    if x >= sn && y >= sm {
                        final_d = d;
                        final_k = k;
                        break 'search;
                    }

                    v[(V_OFFSET + k) as usize] = x as i32;
                    if k < next_k_min {
                        next_k_min = k;
                    }
                    if k > next_k_max {
                        next_k_max = k;
                    }
                }
            }

            k += 2;
            step_idx += 1;
        }

        state_cursor += aligned_k;
        if next_k_min > next_k_max {
            return false;
        }
        prev_k_min = next_k_min;
        prev_k_max = next_k_max;
    }

    if final_d == 0 {
        return false;
    }

    let rev_base = *n_runs + 2;
    if rev_base + final_d * 2 + 4 >= 32768 {
        return false;
    }
    let mut cur = rev_base;
    let mut cur_x = sn;
    let mut cur_k = final_k;
    for d in (1..=final_d).rev() {
        let s_idx = (d_state_off[d] as usize) + (((cur_k - d_k_min[d] as isize) >> 1) as usize);
        let start_x = (*trace_x_ptr.add(s_idx)) as usize;
        let took_del = (((*trace_del_ptr.add(s_idx >> 5)) >> (s_idx & 31)) & 1) != 0;
        let snake = cur_x - start_x;
        if snake > 0 {
            run_kind[cur] = 0;
            run_cnt[cur] = snake as u16;
            cur += 1;
        }
        let kind = if took_del { 1u8 } else { 2u8 };
        if cur > rev_base && run_kind[cur - 1] == kind {
            run_cnt[cur - 1] += 1;
        } else {
            run_kind[cur] = kind;
            run_cnt[cur] = 1;
            cur += 1;
        }
        if took_del {
            cur_x = start_x - 1;
            cur_k -= 1;
        } else {
            cur_x = start_x;
            cur_k += 1;
        }
    }
    if cur_x > 0 {
        run_kind[cur] = 0;
        run_cnt[cur] = cur_x as u16;
        cur += 1;
    }
    run_kind[rev_base..cur].reverse();
    run_cnt[rev_base..cur].reverse();
    for idx in rev_base..cur {
        let knd = run_kind[idx];
        let cnt = run_cnt[idx];
        if !push_run(run_kind, run_cnt, n_runs, knd, cnt) {
            return false;
        }
    }
    true
}

unsafe fn solve_all_segments(n_mid: usize, m_mid: usize, n_anc: usize, n_runs: &mut usize) -> bool {
    let old_id = &*(&raw const OLD_ID);
    let new_id = &*(&raw const NEW_ID);
    let anc_x = &*(&raw const ANC_X);
    let anc_y = &*(&raw const ANC_Y);

    if n_anc == 0 {
        let u = small_gap_edits(&old_id[..n_mid], &new_id[..m_mid]);
        return solve_myers_segment(0, n_mid, 0, m_mid, u, n_runs);
    }

    // Use ARENA temporarily for LIS tail_idx & prev before solve_myers_segment uses ARENA!
    let arena_ptr = (&raw mut ARENA.0) as *mut u16;
    let tail_idx = core::slice::from_raw_parts_mut(arena_ptr, MAX_LINES + 4);
    let prev = core::slice::from_raw_parts_mut(arena_ptr.add(MAX_LINES + 4), MAX_LINES + 4);
    let seq = &mut *(&raw mut LIS_SEQ);
    let mut lis_len = 0usize;

    for a in 0..n_anc {
        let y = anc_y[a];
        let mut lo = 0usize;
        let mut hi = lis_len;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if anc_y[tail_idx[mid] as usize] < y {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        prev[a] = if lo > 0 { tail_idx[lo - 1] } else { u16::MAX };
        tail_idx[lo] = a as u16;
        if lo == lis_len {
            lis_len += 1;
        }
    }

    let mut cur = tail_idx[lis_len - 1];
    for k in (0..lis_len).rev() {
        seq[k] = cur;
        cur = prev[cur as usize];
    }

    let p_old = &*(&raw const P_OLD);
    let p_new = &*(&raw const P_NEW);
    let uniq_old = &*(&raw const UNIQ_OLD);
    let old_last_new1 = &*(&raw const OLD_LAST_NEW1);
    let new_last_old1 = &*(&raw const NEW_LAST_OLD1);

    let is_uniq_old = |idx: usize| -> bool { ((uniq_old[idx >> 5] >> (idx & 31)) & 1) != 0 };

    let mut seg_ox = 0usize;
    let mut seg_oy = 0usize;
    let mut seg_u = 0usize;
    let mut gap_px = 0usize;
    let mut gap_py = 0usize;

    let mut k = 0usize;
    while k < lis_len {
        let idx0 = seq[k] as usize;
        let ox = anc_x[idx0] as usize;
        let oy = anc_y[idx0] as usize;

        if ox < gap_px || oy < gap_py {
            k += 1;
            continue;
        }

        // Expand into maximal equal snake [sx..sx+w, sy..sy+w] (allowing interior blank/brace lines)
        let mut sx = ox;
        let mut sy = oy;
        while sx > gap_px && sy > gap_py && old_id[sx - 1] == new_id[sy - 1] {
            sx -= 1;
            sy -= 1;
        }
        let mut w = 1usize;
        while sx + w < n_mid && sy + w < m_mid && old_id[sx + w] == new_id[sy + w] {
            w += 1;
        }

        let gap_u = if sx > gap_px || sy > gap_py {
            small_gap_edits(&old_id[gap_px..sx], &new_id[gap_py..sy])
        } else {
            0
        };
        let cand_u = seg_u + gap_u;

        // Provably Exact Midpoint Snake-Domination Theorem:
        // Split Snake = [sx..sx+w, sy..sy+w] at (mx, my) = (sx + half, sy + half).
        // Let uniq_1 = count of 1-to-1 globally unique lines in S_1 = [sx..mx],
        // and uniq_2 = count of 1-to-1 globally unique lines in S_2 = [mx..sx+w].
        // 1) Any path bypassing S_1 above makes <= (n1 - po1 + r_1) + L_after(mx,my) matches vs
        //    M_11 + (uniq_1 + r_1) + L_after(mx,my) through S_1; r_1 cancels, so uniq_1 > (n1 - po1) - M_11
        //    strictly rules out Bypass-Above (and uniq_1 > (m1 - pn1) - M_11 rules out Bypass-Below).
        //    Also bounded by cross-occurrences cross_o / cross_n of S_1 + Left into Right(mx,my).
        // 2) Once an optimal greedy Myers path hits ANY 1-to-1 unique diagonal edge in S_1, stepping off
        //    before (mx, my) and bypassing S_2 loses uniq_2 >= 4 matches (>= 8 edits), so greedy Myers
        //    unconditionally slides straight through (mx, my) to (sx + w, sy + w).
        if cand_u > 0 && w >= 6 {
            let mut uniq_2 = 0usize;
            let mut split_off = w;
            while split_off > 0 && uniq_2 < 2 {
                split_off -= 1;
                if is_uniq_old(sx + split_off) {
                    uniq_2 += 1;
                }
            }
            let mx = sx + split_off;
            let my = sy + split_off;
            let mut uniq_1 = 0usize;
            for t in sx..mx {
                if is_uniq_old(t) {
                    uniq_1 += 1;
                }
            }

            if uniq_1 >= 2 && uniq_2 >= 2 {
                let r_1 = split_off - uniq_1;
                let n1 = sx - seg_ox;
                let m1 = sy - seg_oy;
                let m11 = (n1 + m1 - cand_u) >> 1;
                let po1 = (p_old[seg_ox] - p_old[sx]) as usize;
                let pn1 = (p_new[seg_oy] - p_new[sy]) as usize;
                let ub_above = (n1 - po1) - m11;
                let ub_below = (m1 - pn1) - m11;

                let ok_above = if uniq_1 > ub_above {
                    true
                } else if uniq_1 <= r_1 {
                    false
                } else {
                    // Exact LCS super-additivity suffix scan over x0 in [seg_ox..sx)
                    let thresh_n = my as u16;
                    let lim_o = (uniq_1 - r_1) as isize;
                    let mut max_ex = 0isize;
                    let mut c_cross = 0isize;
                    let mut u_lis = 0isize;
                    let mut cur_y0 = sy;
                    let mut r_ptr = k;
                    while r_ptr > 0 && (anc_x[seq[r_ptr - 1] as usize] as usize) >= sx {
                        r_ptr -= 1;
                    }
                    let mut x0 = sx;
                    while x0 > seg_ox {
                        x0 -= 1;
                        if old_last_new1[x0] > thresh_n {
                            c_cross += 1;
                        }
                        if r_ptr > 0 {
                            let ai = seq[r_ptr - 1] as usize;
                            let ax = anc_x[ai] as usize;
                            let ay = anc_y[ai] as usize;
                            if ax == x0 && ax >= seg_ox && ay >= seg_oy && ay < sy {
                                r_ptr -= 1;
                                u_lis += 1;
                                cur_y0 = ay;
                            }
                        }
                        let ex = if u_lis == 0 {
                            c_cross
                        } else {
                            let pn_tail = (p_new[cur_y0] - p_new[sy]) as isize;
                            ((sy - cur_y0) as isize) - pn_tail + c_cross - 2 * u_lis
                        };
                        if ex > max_ex {
                            max_ex = ex;
                            if max_ex >= lim_o {
                                break;
                            }
                        }
                    }
                    max_ex < lim_o
                };

                let ok_below = if ok_above {
                    if uniq_1 > ub_below {
                        true
                    } else if uniq_1 <= r_1 {
                        false
                    } else {
                        let thresh_o = mx as u16;
                        let lim_n = (uniq_1 - r_1) as isize;
                        let mut max_ex = 0isize;
                        let mut c_cross = 0isize;
                        let mut u_lis = 0isize;
                        let mut cur_x0 = sx;
                        let mut r_ptr = k;
                        while r_ptr > 0 && (anc_y[seq[r_ptr - 1] as usize] as usize) >= sy {
                            r_ptr -= 1;
                        }
                        let mut y0 = sy;
                        while y0 > seg_oy {
                            y0 -= 1;
                            if new_last_old1[y0] > thresh_o {
                                c_cross += 1;
                            }
                            if r_ptr > 0 {
                                let ai = seq[r_ptr - 1] as usize;
                                let ax = anc_x[ai] as usize;
                                let ay = anc_y[ai] as usize;
                                if ay == y0 && ay >= seg_oy && ax >= seg_ox && ax < sx {
                                    r_ptr -= 1;
                                    u_lis += 1;
                                    cur_x0 = ax;
                                }
                            }
                            let ex = if u_lis == 0 {
                                c_cross
                            } else {
                                let po_tail = (p_old[cur_x0] - p_old[sx]) as isize;
                                ((sx - cur_x0) as isize) - po_tail + c_cross - 2 * u_lis
                            };
                            if ex > max_ex {
                                max_ex = ex;
                                if max_ex >= lim_n {
                                    break;
                                }
                            }
                        }
                        max_ex < lim_n
                    }
                } else {
                    false
                };

                if ok_above && ok_below {
                    if !solve_myers_segment(seg_ox, mx, seg_oy, my, cand_u, n_runs) {
                        return false;
                    }
                    seg_ox = mx;
                    seg_oy = my;
                    seg_u = 0;
                    gap_px = sx + w;
                    gap_py = sy + w;
                    k += 1;
                    continue;
                }
            }
        }

        seg_u = cand_u;
        gap_px = sx + w;
        gap_py = sy + w;
        k += 1;
    }

    if gap_px < n_mid || gap_py < m_mid {
        seg_u += small_gap_edits(&old_id[gap_px..n_mid], &new_id[gap_py..m_mid]);
    }
    solve_myers_segment(seg_ox, n_mid, seg_oy, m_mid, seg_u, n_runs)
}

#[no_mangle]
pub unsafe extern "C" fn diff_ascii(old_len: usize, new_len: usize) -> u32 {
    if old_len > MAX_TEXT || new_len > MAX_TEXT {
        return u32::MAX;
    }
    let old_buf = core::slice::from_raw_parts(&raw const OLD_BUF as *const u8, old_len);
    let new_buf = core::slice::from_raw_parts(&raw const NEW_BUF as *const u8, new_len);
    let old_offs = &mut *(&raw mut OLD_OFFS);
    let new_offs = &mut *(&raw mut NEW_OFFS);

    let n = tokenize_simd(old_buf, old_offs);
    let m = tokenize_simd(new_buf, new_offs);
    if n >= MAX_LINES || m >= MAX_LINES {
        return u32::MAX;
    }

    let mut prefix = 0usize;
    while prefix < n && prefix < m {
        let a = &old_buf[old_offs[prefix] as usize..old_offs[prefix + 1] as usize];
        let b = &new_buf[new_offs[prefix] as usize..new_offs[prefix + 1] as usize];
        if !slice_eq(a, b) {
            break;
        }
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix < n - prefix && suffix < m - prefix {
        let ai = n - 1 - suffix;
        let bi = m - 1 - suffix;
        let a = &old_buf[old_offs[ai] as usize..old_offs[ai + 1] as usize];
        let b = &new_buf[new_offs[bi] as usize..new_offs[bi + 1] as usize];
        if !slice_eq(a, b) {
            break;
        }
        suffix += 1;
    }

    let n_mid = n - prefix - suffix;
    let m_mid = m - prefix - suffix;

    if n_mid == 0 && m_mid == 0 {
        let out = core::slice::from_raw_parts_mut((&raw mut ARENA.0) as *mut u8, MAX_OUT);
        let hdr = b"makefun-diff/1 old=";
        out[..hdr.len()].copy_from_slice(hdr);
        let mut at = hdr.len();
        at = write_u32_ascii(out, at, n);
        out[at..at + 5].copy_from_slice(b" new=");
        at += 5;
        at = write_u32_ascii(out, at, m);
        let tail = b" hunks=0 deleted=0 inserted=0\n";
        out[at..at + tail.len()].copy_from_slice(tail);
        return (at + tail.len()) as u32;
    }

    let run_kind = &mut *(&raw mut RUN_KIND);
    let run_cnt = &mut *(&raw mut RUN_CNT);
    let mut n_runs = 0usize;

    if prefix > 0 {
        run_kind[n_runs] = 0;
        run_cnt[n_runs] = prefix as u16;
        n_runs += 1;
    }

    if n_mid == 0 {
        run_kind[n_runs] = 2;
        run_cnt[n_runs] = m_mid as u16;
        n_runs += 1;
    } else if m_mid == 0 {
        run_kind[n_runs] = 1;
        run_cnt[n_runs] = n_mid as u16;
        n_runs += 1;
    } else {
        // Phase A: use hot ARENA for hash table + unique line counts & last occurrence positions
        let arena_ptr = (&raw mut ARENA.0) as *mut u8;
        let ht_hash = core::slice::from_raw_parts_mut(arena_ptr as *mut u32, HT_SIZE);
        let ht_id = core::slice::from_raw_parts_mut(arena_ptr.add(262144) as *mut u16, HT_SIZE);
        let rep_off = core::slice::from_raw_parts_mut(arena_ptr.add(393216) as *mut u32, MAX_LINES + 4);
        let rep_len = core::slice::from_raw_parts_mut(arena_ptr.add(593232) as *mut u16, MAX_LINES + 4);
        let old_cnt = core::slice::from_raw_parts_mut(arena_ptr.add(693240) as *mut u16, MAX_LINES + 4);
        let new_cnt = core::slice::from_raw_parts_mut(arena_ptr.add(793248) as *mut u16, MAX_LINES + 4);
        let last_old_by_id = core::slice::from_raw_parts_mut(arena_ptr.add(893256) as *mut u16, MAX_LINES + 4);
        let last_new_by_id = core::slice::from_raw_parts_mut(arena_ptr.add(993264) as *mut u16, MAX_LINES + 4);
        ht_id.fill(0);

        let old_id = &mut *(&raw mut OLD_ID);
        let new_id = &mut *(&raw mut NEW_ID);

        let mut num_unique = 0usize;

        for i in 0..n_mid {
            let s_off = old_offs[prefix + i] as usize;
            let e_off = old_offs[prefix + i + 1] as usize;
            if e_off - s_off > u16::MAX as usize {
                return u32::MAX;
            }
            let sl = &old_buf[s_off..e_off];
            let h = hash_bytes(sl);
            let mut slot = (h as usize) & HT_MASK;
            let assigned: u16;
            loop {
                let id0 = ht_id[slot];
                if id0 == 0 {
                    num_unique += 1;
                    let id = num_unique as u16;
                    ht_id[slot] = id;
                    ht_hash[slot] = h;
                    rep_off[num_unique] = s_off as u32;
                    rep_len[num_unique] = (e_off - s_off) as u16;
                    old_cnt[num_unique] = 1;
                    new_cnt[num_unique] = 0;
                    last_old_by_id[num_unique] = i as u16;
                    assigned = id;
                    break;
                }
                if ht_hash[slot] == h {
                    let id = id0 as usize;
                    let ro = rep_off[id] as usize;
                    let rl = rep_len[id] as usize;
                    if slice_eq(sl, &old_buf[ro..ro + rl]) {
                        old_cnt[id] = old_cnt[id].saturating_add(1);
                        last_old_by_id[id] = i as u16;
                        assigned = id0;
                        break;
                    }
                }
                slot = (slot + 1) & HT_MASK;
            }
            old_id[i] = assigned;
        }

        for j in 0..m_mid {
            let s_off = new_offs[prefix + j] as usize;
            let e_off = new_offs[prefix + j + 1] as usize;
            let sl = &new_buf[s_off..e_off];
            let h = hash_bytes(sl);
            let mut slot = (h as usize) & HT_MASK;
            let mut found = u16::MAX;
            loop {
                let id0 = ht_id[slot];
                if id0 == 0 {
                    break;
                }
                if ht_hash[slot] == h {
                    let id = id0 as usize;
                    let ro = rep_off[id] as usize;
                    let rl = rep_len[id] as usize;
                    if slice_eq(sl, &old_buf[ro..ro + rl]) {
                        new_cnt[id] = new_cnt[id].saturating_add(1);
                        last_new_by_id[id] = j as u16;
                        found = id0;
                        break;
                    }
                }
                slot = (slot + 1) & HT_MASK;
            }
            new_id[j] = found;
        }

        let anc_x = &mut *(&raw mut ANC_X);
        let anc_y = &mut *(&raw mut ANC_Y);
        let uniq_old = &mut *(&raw mut UNIQ_OLD);
        let old_last_new1 = &mut *(&raw mut OLD_LAST_NEW1);
        let new_last_old1 = &mut *(&raw mut NEW_LAST_OLD1);
        let uniq_words = (n_mid + 31) >> 5;
        for w in 0..uniq_words {
            uniq_old[w] = 0;
        }

        let mut n_anc = 0usize;
        for i in 0..n_mid {
            let id = old_id[i] as usize;
            if new_cnt[id] == 0 {
                old_id[i] = 0;
                old_last_new1[i] = 0;
            } else {
                old_last_new1[i] = last_new_by_id[id] + 1;
                if old_cnt[id] == 1 && new_cnt[id] == 1 {
                    uniq_old[i >> 5] |= 1u32 << (i & 31);
                    anc_x[n_anc] = i as u16;
                    anc_y[n_anc] = last_new_by_id[id];
                    n_anc += 1;
                }
            }
        }
        for j in 0..m_mid {
            let fid = new_id[j];
            new_last_old1[j] = if fid == u16::MAX {
                0
            } else {
                last_old_by_id[fid as usize] + 1
            };
        }
        for pad in 0..4 {
            old_id[n_mid + pad] = 0;
            new_id[m_mid + pad] = u16::MAX;
        }

        let p_old = &mut *(&raw mut P_OLD);
        let p_new = &mut *(&raw mut P_NEW);
        p_old[n_mid] = 0;
        for i in (0..n_mid).rev() {
            p_old[i] = p_old[i + 1] + (old_id[i] == 0) as u16;
        }
        p_new[m_mid] = 0;
        for j in (0..m_mid).rev() {
            p_new[j] = p_new[j + 1] + (new_id[j] == u16::MAX) as u16;
        }

        if !solve_all_segments(n_mid, m_mid, n_anc, &mut n_runs) {
            return u32::MAX;
        }
    }

    if suffix > 0 && !push_run(run_kind, run_cnt, &mut n_runs, 0, suffix as u16) {
        return u32::MAX;
    }

    let chg_o = &mut *(&raw mut CHG_O);
    let chg_p = &mut *(&raw mut CHG_P);
    let chg_dels = &mut *(&raw mut CHG_DELS);
    let chg_ins = &mut *(&raw mut CHG_INS);
    let mut n_chg = 0usize;
    let mut o = 0usize;
    let mut p = 0usize;
    let mut deleted = 0usize;
    let mut inserted = 0usize;

    for r in 0..n_runs {
        let rk = run_kind[r];
        let rc = run_cnt[r] as usize;
        if rk == 0 {
            o += rc;
            p += rc;
            continue;
        }
        if n_chg == 0
            || (chg_o[n_chg - 1] as usize) + (chg_dels[n_chg - 1] as usize) != o
            || (chg_p[n_chg - 1] as usize) + (chg_ins[n_chg - 1] as usize) != p
        {
            if n_chg >= 16380 {
                return u32::MAX;
            }
            chg_o[n_chg] = o as u16;
            chg_p[n_chg] = p as u16;
            chg_dels[n_chg] = 0;
            chg_ins[n_chg] = 0;
            n_chg += 1;
        }
        if rk == 1 {
            chg_dels[n_chg - 1] += rc as u16;
            o += rc;
            deleted += rc;
        } else {
            chg_ins[n_chg - 1] += rc as u16;
            p += rc;
            inserted += rc;
        }
    }

    let hunk_start = &mut *(&raw mut HUNK_START);
    let mut n_hunks = 0usize;
    for i in 0..n_chg {
        if i == 0 {
            hunk_start[0] = 0;
            n_hunks = 1;
        } else {
            let prev_end_o = (chg_o[i - 1] as usize) + (chg_dels[i - 1] as usize);
            if (chg_o[i] as usize) - prev_end_o > 2 * CONTEXT {
                hunk_start[n_hunks] = i as u16;
                n_hunks += 1;
            }
        }
    }
    hunk_start[n_hunks] = n_chg as u16;

    // Now format patch into the ALREADY-HOT ARENA!
    let out = core::slice::from_raw_parts_mut((&raw mut ARENA.0) as *mut u8, MAX_OUT);
    let hdr = b"makefun-diff/1 old=";
    out[..hdr.len()].copy_from_slice(hdr);
    let mut at = hdr.len();
    at = write_u32_ascii(out, at, n);
    out[at..at + 5].copy_from_slice(b" new=");
    at += 5;
    at = write_u32_ascii(out, at, m);
    out[at..at + 7].copy_from_slice(b" hunks=");
    at += 7;
    at = write_u32_ascii(out, at, n_hunks);
    out[at..at + 9].copy_from_slice(b" deleted=");
    at += 9;
    at = write_u32_ascii(out, at, deleted);
    out[at..at + 10].copy_from_slice(b" inserted=");
    at += 10;
    at = write_u32_ascii(out, at, inserted);
    out[at] = b'\n';
    at += 1;

    for h in 0..n_hunks {
        let hs = hunk_start[h] as usize;
        let he = hunk_start[h + 1] as usize;
        let first_o = chg_o[hs] as usize;
        let first_p = chg_p[hs] as usize;
        let last_o = chg_o[he - 1] as usize;
        let last_p = chg_p[he - 1] as usize;
        let last_dels = chg_dels[he - 1] as usize;
        let last_ins = chg_ins[he - 1] as usize;

        let old_start = first_o.saturating_sub(CONTEXT);
        let new_start = first_p - (first_o - old_start);
        let after = core::cmp::min(CONTEXT, n - (last_o + last_dels));
        let old_end = last_o + last_dels + after;
        let new_end = last_p + last_ins + after;

        if at + 64 >= MAX_OUT {
            return u32::MAX;
        }
        out[at] = b'@';
        out[at + 1] = b' ';
        at += 2;
        at = write_u32_ascii(out, at, old_start + 1);
        out[at] = b' ';
        at += 1;
        at = write_u32_ascii(out, at, old_end - old_start);
        out[at] = b' ';
        at += 1;
        at = write_u32_ascii(out, at, new_start + 1);
        out[at] = b' ';
        at += 1;
        at = write_u32_ascii(out, at, new_end - new_start);
        out[at] = b'\n';
        at += 1;

        let mut cur_o = old_start;
        for ci in hs..he {
            let co = chg_o[ci] as usize;
            let cp = chg_p[ci] as usize;
            let cd = chg_dels[ci] as usize;
            let cins = chg_ins[ci] as usize;

            while cur_o < co {
                let sl = &old_buf[old_offs[cur_o] as usize..old_offs[cur_o + 1] as usize];
                if at + sl.len() + 8 >= MAX_OUT {
                    return u32::MAX;
                }
                at = write_patch_line(out, at, b'=', sl);
                cur_o += 1;
            }
            for di in 0..cd {
                let idx = co + di;
                let sl = &old_buf[old_offs[idx] as usize..old_offs[idx + 1] as usize];
                if at + sl.len() + 8 >= MAX_OUT {
                    return u32::MAX;
                }
                at = write_patch_line(out, at, b'-', sl);
            }
            for ii in 0..cins {
                let idx = cp + ii;
                let sl = &new_buf[new_offs[idx] as usize..new_offs[idx + 1] as usize];
                if at + sl.len() + 8 >= MAX_OUT {
                    return u32::MAX;
                }
                at = write_patch_line(out, at, b'+', sl);
            }
            cur_o = co + cd;
        }
        while cur_o < old_end {
            let sl = &old_buf[old_offs[cur_o] as usize..old_offs[cur_o + 1] as usize];
            if at + sl.len() + 8 >= MAX_OUT {
                return u32::MAX;
            }
            at = write_patch_line(out, at, b'=', sl);
            cur_o += 1;
        }
    }

    at as u32
}
