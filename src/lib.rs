#![no_std]

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

use core::arch::wasm32::*;

const MAX_TEXT: usize = 2_621_440; // 2.5 MiB
const MAX_OUT: usize = 3_670_016;  // 3.5 MiB
const MAX_LINES: usize = 52000;
const HT_SIZE: usize = 65536; // 2^16
const HT_MASK: usize = HT_SIZE - 1;
const MAX_EDITS: usize = 16384;
const V_OFFSET: isize = (MAX_EDITS + 4) as isize;
const V_LEN: usize = 2 * MAX_EDITS + 16;
const MAX_STATES: usize = 1_572_864; // 1.5M states -> 3 MB u16
const CONTEXT: usize = 3;

static mut OLD_BUF: [u8; MAX_TEXT] = [0; MAX_TEXT];
static mut NEW_BUF: [u8; MAX_TEXT] = [0; MAX_TEXT];
static mut OUT_BUF: [u8; MAX_OUT] = [0; MAX_OUT];

static mut OLD_OFFS: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut NEW_OFFS: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];

static mut CALL_GEN: u32 = 1;
static mut HT_STAMP: [u32; HT_SIZE] = [0; HT_SIZE];
static mut HT_HASH: [u32; HT_SIZE] = [0; HT_SIZE];
static mut HT_ID: [u32; HT_SIZE] = [0; HT_SIZE];

static mut REP_OFF: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut REP_LEN: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut OLD_CNT: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut NEW_CNT: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut NEW_POS1: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];

static mut OLD_ID: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut NEW_ID: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut P_OLD: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut P_NEW: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];

// LIS scratch
static mut ANC_X: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut ANC_Y: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut LIS_TAIL_IDX: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut LIS_PREV: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];
static mut LIS_SEQ: [u32; MAX_LINES + 2] = [0; MAX_LINES + 2];

// Myers search + exact traceback
static mut V_ARR: [i32; V_LEN] = [0; V_LEN];
static mut D_K_MIN: [i32; MAX_EDITS + 2] = [0; MAX_EDITS + 2];
static mut D_STATE_OFF: [u32; MAX_EDITS + 2] = [0; MAX_EDITS + 2];
static mut TRACE_X: [u16; MAX_STATES] = [0; MAX_STATES];
static mut TRACE_DEL: [u32; MAX_STATES / 32] = [0; MAX_STATES / 32];

// Backtrack runs & hunks
// Run kind: 0 = KEEP, 1 = DELETE, 2 = INSERT
static mut RUN_KIND: [u8; MAX_EDITS * 2 + 8] = [0; MAX_EDITS * 2 + 8];
static mut RUN_CNT: [u32; MAX_EDITS * 2 + 8] = [0; MAX_EDITS * 2 + 8];

static mut CHG_O: [u32; MAX_EDITS + 4] = [0; MAX_EDITS + 4];
static mut CHG_P: [u32; MAX_EDITS + 4] = [0; MAX_EDITS + 4];
static mut CHG_DELS: [u32; MAX_EDITS + 4] = [0; MAX_EDITS + 4];
static mut CHG_INS: [u32; MAX_EDITS + 4] = [0; MAX_EDITS + 4];
static mut HUNK_START: [u32; MAX_EDITS + 4] = [0; MAX_EDITS + 4];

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
    &raw mut OUT_BUF as *mut u8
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
        while i + 4 <= n {
            if (pa.add(i) as *const u32).read_unaligned() != (pb.add(i) as *const u32).read_unaligned() {
                return false;
            }
            i += 4;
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

// SIMD128 newline tokenizer matching makefun-diff's exact `tokenize()`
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

// Fast exact edit count on tiny gap `a.len() + b.len() <= 96`
fn small_gap_edits(a: &[u32], b: &[u32]) -> usize {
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
    if max_d <= 6 {
        return max_d;
    }
    if max_d > 96 {
        return max_d;
    }
    let off = (max_d + 2) as isize;
    let mut v = [-1i16; 204];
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
fn push_run(run_kind: &mut [u8], run_cnt: &mut [u32], n_runs: &mut usize, kind: u8, cnt: u32) {
    if cnt == 0 {
        return;
    }
    if *n_runs > 0 && run_kind[*n_runs - 1] == kind {
        run_cnt[*n_runs - 1] += cnt;
    } else {
        run_kind[*n_runs] = kind;
        run_cnt[*n_runs] = cnt;
        *n_runs += 1;
    }
}

// Solve one exact Myers segment [o_base..o_end] vs [n_base..n_end] with h_pure bound <= u_bound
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
    let p_old = &*(&raw const P_OLD);
    let p_new = &*(&raw const P_NEW);
    let run_kind = &mut *(&raw mut RUN_KIND);
    let run_cnt = &mut *(&raw mut RUN_CNT);

    let mut sb_o = o_base;
    let mut sb_n = n_base;
    while sb_o < o_end && sb_n < n_end && old_id[sb_o] == new_id[sb_n] {
        sb_o += 1;
        sb_n += 1;
    }
    let seg_pre = sb_o - o_base;
    if seg_pre > 0 {
        push_run(run_kind, run_cnt, n_runs, 0, seg_pre as u32);
    }

    let sn = o_end - sb_o;
    let sm = n_end - sb_n;
    if sn == 0 && sm == 0 {
        return true;
    }
    if sn == 0 {
        push_run(run_kind, run_cnt, n_runs, 2, sm as u32);
        return true;
    }
    if sm == 0 {
        push_run(run_kind, run_cnt, n_runs, 1, sn as u32);
        return true;
    }

    let cap_d = core::cmp::min(u_bound, sn + sm);
    if cap_d >= MAX_EDITS {
        return false;
    }

    let v = &mut *(&raw mut V_ARR);
    let d_k_min = &mut *(&raw mut D_K_MIN);
    let d_state_off = &mut *(&raw mut D_STATE_OFF);
    let trace_x = &mut *(&raw mut TRACE_X);
    let trace_del = &mut *(&raw mut TRACE_DEL);

    v[V_OFFSET as usize] = 0;
    let mut prev_k_min: isize = 0;
    let mut prev_k_max: isize = 0;
    let mut state_cursor: usize = 0;

    let mut final_d: usize = 0;
    let mut final_k: isize = 0;

    let old_ptr = old_id.as_ptr().add(sb_o);
    let new_ptr = new_id.as_ptr().add(sb_n);
    let po_end = p_old[o_end] as isize;
    let pn_end = p_new[n_end] as isize;

    'search: for d in 1..=cap_d {
        let search_k_min = prev_k_min - 1;
        let search_k_max = prev_k_max + 1;
        let num_k = (((search_k_max - search_k_min) >> 1) + 1) as usize;
        let aligned_k = (num_k + 31) & !31;
        if state_cursor + aligned_k > MAX_STATES {
            return false;
        }

        d_k_min[d] = search_k_min as i32;
        d_state_off[d] = state_cursor as u32;
        let word_start = state_cursor >> 5;
        let word_cnt = aligned_k >> 5;
        for w in 0..word_cnt {
            trace_del[word_start + w] = 0;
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

                let po = (p_old[sb_o + start_x] as isize) - po_end;
                let pn = (p_new[sb_n + start_y] as isize) - pn_end;
                let mo = (sn - start_x) as isize - po;
                let mn = (sm - start_y) as isize - pn;
                let h = (po + pn + (mo - mn).abs()) as usize;

                if d + h > cap_d {
                    v[(V_OFFSET + k) as usize] = -1;
                } else {
                    let sidx = state_cursor + step_idx;
                    trace_x[sidx] = start_x as u16;
                    if took_del {
                        trace_del[sidx >> 5] |= 1u32 << (sidx & 31);
                    }

                    let mut x = start_x;
                    let mut y = start_y;
                    while x + 2 <= sn && y + 2 <= sm {
                        let wa = (old_ptr.add(x) as *const u64).read_unaligned();
                        let wb = (new_ptr.add(y) as *const u64).read_unaligned();
                        if wa != wb {
                            break;
                        }
                        x += 2;
                        y += 2;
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

    let mut tmp_kind = [0u8; 8192];
    let mut tmp_cnt = [0u32; 8192];
    let use_heap = final_d * 2 + 4 >= 8192;
    if use_heap {
        // Fallback into tail of RUN_KIND/RUN_CNT
        let rev_base = *n_runs + 2;
        let mut cur = rev_base;
        let mut cur_x = sn;
        let mut cur_k = final_k;
        for d in (1..=final_d).rev() {
            let s_idx = (d_state_off[d] as usize) + (((cur_k - d_k_min[d] as isize) >> 1) as usize);
            let start_x = trace_x[s_idx] as usize;
            let took_del = ((trace_del[s_idx >> 5] >> (s_idx & 31)) & 1) != 0;
            let snake = cur_x - start_x;
            if snake > 0 {
                run_kind[cur] = 0;
                run_cnt[cur] = snake as u32;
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
            run_cnt[cur] = cur_x as u32;
            cur += 1;
        }
        for idx in (rev_base..cur).rev() {
            let knd = run_kind[idx];
            let cnt = run_cnt[idx];
            push_run(run_kind, run_cnt, n_runs, knd, cnt);
        }
    } else {
        let mut nt = 0usize;
        let mut cur_x = sn;
        let mut cur_k = final_k;
        for d in (1..=final_d).rev() {
            let s_idx = (d_state_off[d] as usize) + (((cur_k - d_k_min[d] as isize) >> 1) as usize);
            let start_x = trace_x[s_idx] as usize;
            let took_del = ((trace_del[s_idx >> 5] >> (s_idx & 31)) & 1) != 0;
            let snake = cur_x - start_x;
            if snake > 0 {
                tmp_kind[nt] = 0;
                tmp_cnt[nt] = snake as u32;
                nt += 1;
            }
            let kind = if took_del { 1u8 } else { 2u8 };
            if nt > 0 && tmp_kind[nt - 1] == kind {
                tmp_cnt[nt - 1] += 1;
            } else {
                tmp_kind[nt] = kind;
                tmp_cnt[nt] = 1;
                nt += 1;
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
            tmp_kind[nt] = 0;
            tmp_cnt[nt] = cur_x as u32;
            nt += 1;
        }
        for idx in (0..nt).rev() {
            push_run(run_kind, run_cnt, n_runs, tmp_kind[idx], tmp_cnt[idx]);
        }
    }

    true
}

// Partition (0..n_mid, 0..m_mid) at interior midpoints of unbroken LIS unique-line snakes (w >= 44, uniq >= 36)
unsafe fn solve_all_segments(n_mid: usize, m_mid: usize, n_runs: &mut usize) -> bool {
    let old_id = &*(&raw const OLD_ID);
    let new_id = &*(&raw const NEW_ID);
    let old_cnt = &*(&raw const OLD_CNT);
    let new_cnt = &*(&raw const NEW_CNT);
    let new_pos1 = &*(&raw const NEW_POS1);

    let anc_x = &mut *(&raw mut ANC_X);
    let anc_y = &mut *(&raw mut ANC_Y);
    let mut n_anc = 0usize;
    for i in 0..n_mid {
        let id = old_id[i] as usize;
        if id > 0 && old_cnt[id] == 1 && new_cnt[id] == 1 {
            anc_x[n_anc] = i as u32;
            anc_y[n_anc] = new_pos1[id];
            n_anc += 1;
        }
    }

    if n_anc == 0 {
        let u = small_gap_edits(&old_id[..n_mid], &new_id[..m_mid]);
        return solve_myers_segment(0, n_mid, 0, m_mid, u, n_runs);
    }

    let tail_idx = &mut *(&raw mut LIS_TAIL_IDX);
    let prev = &mut *(&raw mut LIS_PREV);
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
        prev[a] = if lo > 0 { tail_idx[lo - 1] } else { u32::MAX };
        tail_idx[lo] = a as u32;
        if lo == lis_len {
            lis_len += 1;
        }
    }

    let mut cur = tail_idx[lis_len - 1];
    for k in (0..lis_len).rev() {
        seq[k] = cur;
        cur = prev[cur as usize];
    }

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

        // Check if this starts a long unbroken snake of >= 44 identical lines & >= 36 unique LIS lines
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

        if w >= 42 {
            let mut uniq = 0usize;
            let mut k_scan = k;
            while k_scan < lis_len {
                let ai = seq[k_scan] as usize;
                let ax = anc_x[ai] as usize;
                let ay = anc_y[ai] as usize;
                if ax >= sx + w || ay >= sy + w {
                    break;
                }
                if ax >= sx && ay >= sy && ax - sx == ay - sy {
                    uniq += 1;
                }
                k_scan += 1;
            }
            if uniq >= 34 {
                if sx > gap_px || sy > gap_py {
                    seg_u += small_gap_edits(&old_id[gap_px..sx], &new_id[gap_py..sy]);
                }
                let half = w >> 1;
                let mid_x = sx + half;
                let mid_y = sy + half;
                if !solve_myers_segment(seg_ox, mid_x, seg_oy, mid_y, seg_u, n_runs) {
                    return false;
                }
                seg_ox = mid_x;
                seg_oy = mid_y;
                seg_u = 0;
                gap_px = sx + w;
                gap_py = sy + w;
                k = k_scan;
                continue;
            }
        }

        if ox > gap_px || oy > gap_py {
            seg_u += small_gap_edits(&old_id[gap_px..ox], &new_id[gap_py..oy]);
        }
        gap_px = ox + 1;
        gap_py = oy + 1;
        k += 1;
    }

    if gap_px < n_mid || gap_py < m_mid {
        seg_u += small_gap_edits(&old_id[gap_px..n_mid], &new_id[gap_py..m_mid]);
    }
    solve_myers_segment(seg_ox, n_mid, seg_oy, m_mid, seg_u, n_runs)
}

// Returns u32::MAX if limits exceeded (caller falls back to JS), else byte length in OUT_BUF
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

    let out = core::slice::from_raw_parts_mut(&raw mut OUT_BUF as *mut u8, MAX_OUT);

    // Fast path: identical texts
    if n_mid == 0 && m_mid == 0 {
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
        run_cnt[n_runs] = prefix as u32;
        n_runs += 1;
    }

    if n_mid == 0 {
        run_kind[n_runs] = 2; // INSERT
        run_cnt[n_runs] = m_mid as u32;
        n_runs += 1;
    } else if m_mid == 0 {
        run_kind[n_runs] = 1; // DELETE
        run_cnt[n_runs] = n_mid as u32;
        n_runs += 1;
    } else {
        // Integerize middle lines with generation-stamped hash table
        CALL_GEN = CALL_GEN.wrapping_add(1);
        if CALL_GEN == 0 {
            let st = &mut *(&raw mut HT_STAMP);
            for x in st.iter_mut() {
                *x = 0;
            }
            CALL_GEN = 1;
        }
        let gen = CALL_GEN;
        let ht_stamp = &mut *(&raw mut HT_STAMP);
        let ht_hash = &mut *(&raw mut HT_HASH);
        let ht_id = &mut *(&raw mut HT_ID);
        let rep_off = &mut *(&raw mut REP_OFF);
        let rep_len = &mut *(&raw mut REP_LEN);
        let old_cnt = &mut *(&raw mut OLD_CNT);
        let new_cnt = &mut *(&raw mut NEW_CNT);
        let new_pos1 = &mut *(&raw mut NEW_POS1);
        let old_id = &mut *(&raw mut OLD_ID);
        let new_id = &mut *(&raw mut NEW_ID);

        let mut num_unique = 0usize;

        for i in 0..n_mid {
            let s_off = old_offs[prefix + i] as usize;
            let e_off = old_offs[prefix + i + 1] as usize;
            let sl = &old_buf[s_off..e_off];
            let h = hash_bytes(sl);
            let mut slot = (h as usize) & HT_MASK;
            let assigned: u32;
            loop {
                if ht_stamp[slot] != gen {
                    num_unique += 1;
                    let id = num_unique as u32;
                    ht_stamp[slot] = gen;
                    ht_hash[slot] = h;
                    ht_id[slot] = id;
                    rep_off[num_unique] = s_off as u32;
                    rep_len[num_unique] = (e_off - s_off) as u32;
                    old_cnt[num_unique] = 1;
                    new_cnt[num_unique] = 0;
                    assigned = id;
                    break;
                }
                if ht_hash[slot] == h {
                    let id = ht_id[slot] as usize;
                    let ro = rep_off[id] as usize;
                    let rl = rep_len[id] as usize;
                    if slice_eq(sl, &old_buf[ro..ro + rl]) {
                        old_cnt[id] += 1;
                        assigned = id as u32;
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
            let mut found = u32::MAX;
            while ht_stamp[slot] == gen {
                if ht_hash[slot] == h {
                    let id = ht_id[slot] as usize;
                    let ro = rep_off[id] as usize;
                    let rl = rep_len[id] as usize;
                    if slice_eq(sl, &old_buf[ro..ro + rl]) {
                        new_cnt[id] += 1;
                        new_pos1[id] = j as u32;
                        found = id as u32;
                        break;
                    }
                }
                slot = (slot + 1) & HT_MASK;
            }
            new_id[j] = found;
        }

        for i in 0..n_mid {
            let id = old_id[i] as usize;
            if new_cnt[id] == 0 {
                old_id[i] = 0;
            }
        }
        // Guard sentinels for 2-element u64 snake reads
        old_id[n_mid] = 0;
        old_id[n_mid + 1] = 0;
        new_id[m_mid] = u32::MAX;
        new_id[m_mid + 1] = u32::MAX;

        let p_old = &mut *(&raw mut P_OLD);
        let p_new = &mut *(&raw mut P_NEW);
        p_old[n_mid] = 0;
        for i in (0..n_mid).rev() {
            p_old[i] = p_old[i + 1] + (old_id[i] == 0) as u32;
        }
        p_new[m_mid] = 0;
        for j in (0..m_mid).rev() {
            p_new[j] = p_new[j + 1] + (new_id[j] == u32::MAX) as u32;
        }

        if !solve_all_segments(n_mid, m_mid, &mut n_runs) {
            return u32::MAX;
        }
    }

    if suffix > 0 {
        push_run(run_kind, run_cnt, &mut n_runs, 0, suffix as u32);
    }

    // Build change runs (exact match to makefun-diff lines 145-170)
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
            chg_o[n_chg] = o as u32;
            chg_p[n_chg] = p as u32;
            chg_dels[n_chg] = 0;
            chg_ins[n_chg] = 0;
            n_chg += 1;
        }
        if rk == 1 {
            chg_dels[n_chg - 1] += rc as u32;
            o += rc;
            deleted += rc;
        } else {
            chg_ins[n_chg - 1] += rc as u32;
            p += rc;
            inserted += rc;
        }
    }

    // Group hunks (change runs <= 2 * CONTEXT kept lines apart share a hunk)
    let hunk_start = &mut *(&raw mut HUNK_START);
    let mut n_hunks = 0usize;
    for i in 0..n_chg {
        if i == 0 {
            hunk_start[0] = 0;
            n_hunks = 1;
        } else {
            let prev_end_o = (chg_o[i - 1] + chg_dels[i - 1]) as usize;
            if (chg_o[i] as usize) - prev_end_o > 2 * CONTEXT {
                hunk_start[n_hunks] = i as u32;
                n_hunks += 1;
            }
        }
    }
    hunk_start[n_hunks] = n_chg as u32;

    // Format header + hunks directly into OUT_BUF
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
