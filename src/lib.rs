#![no_std]

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

use core::arch::wasm32::*;

const MAX_LINES: usize = 50_000;
const HT_SIZE: usize = 65_536;
const MAX_EDITS: usize = 8_192;
const V_OFFSET: isize = (MAX_EDITS + 4) as isize;
const SCRATCH_BYTES: usize = 720_896;
const ARENA_STATES: usize = 65_536;
const EXT_STATES: usize = 3_145_728;
const CONTEXT: usize = 3;
const SMALL_MAX: usize = 32;
const SMALL_OFF: isize = (SMALL_MAX + 2) as isize;

#[repr(C, align(16))]
struct AlignedScratch([u8; SCRATCH_BYTES]);

#[repr(C)]
#[derive(Copy, Clone)]
struct LineMeta {
    last_old: u16,
    last_new: u16,
    old_cnt: u16,
    new_cnt: u16,
}

static mut SCRATCH: AlignedScratch = AlignedScratch([0; SCRATCH_BYTES]);

static mut OLD_OFFS: [u32; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut NEW_OFFS: [u32; MAX_LINES + 4] = [0; MAX_LINES + 4];

static mut OLD_ID: [u16; MAX_LINES + 8] = [0; MAX_LINES + 8];
static mut NEW_ID: [u16; MAX_LINES + 8] = [0; MAX_LINES + 8];
static mut P_OLD: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut P_NEW: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];

static mut UNIQ_OLD: [u32; (MAX_LINES + 35) / 32] = [0; (MAX_LINES + 35) / 32];
static mut OLD_LAST_NEW1: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut NEW_LAST_OLD1: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut ANC_X: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut ANC_Y: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];
static mut LIS_SEQ: [u16; MAX_LINES + 4] = [0; MAX_LINES + 4];

static mut RUN_KIND: [u8; 32_768] = [0; 32_768];
static mut RUN_CNT: [u16; 32_768] = [0; 32_768];

// L1-resident tiny static workspaces (eliminates per-call stack zeroing across ~3,800 segments!)
static mut SMALL_V: [i32; 2 * SMALL_MAX + 6] = [0; 2 * SMALL_MAX + 6];
static mut SMALL_DK_MIN: [i32; SMALL_MAX + 2] = [0; SMALL_MAX + 2];
static mut SMALL_DOFF: [u16; SMALL_MAX + 2] = [0; SMALL_MAX + 2];
static mut SMALL_TX: [u16; 320] = [0; 320];
static mut SMALL_TDEL: [u8; 320] = [0; 320];
static mut GAP_V: [i16; 520] = [0; 520];

static mut IN_BASE: usize = 0;
static mut IN_CAP: usize = 0;
static mut OUT_BASE: usize = 0;
static mut OUT_CAP: usize = 0;
static mut EXT_TRACE_BASE: usize = 0;
static mut SEG_GEN: u16 = 0;
static mut CASE_SEEN_INIT: bool = false;
static mut CASE_NUM_UNIQUE: usize = 0;

#[no_mangle]
pub unsafe extern "C" fn alloc_io(in_len: usize) -> usize {
    let aligned_in = (in_len + 63) & !63;
    let init_out = core::cmp::max((in_len >> 1) + 262_144, 524_288);
    if IN_BASE == 0 {
        let cur_pages = memory_size(0);
        let need_pages = (aligned_in + init_out + 65_535) >> 16;
        if memory_grow(0, need_pages) == usize::MAX {
            return 0;
        }
        IN_BASE = cur_pages << 16;
        IN_CAP = aligned_in;
        OUT_BASE = IN_BASE + aligned_in;
        OUT_CAP = (need_pages << 16) - aligned_in;
    } else if aligned_in > IN_CAP || OUT_CAP < init_out {
        if EXT_TRACE_BASE != 0 {
            return 0;
        }
        let end_mem = memory_size(0) << 16;
        let need_end = IN_BASE + aligned_in + init_out;
        if need_end > end_mem {
            let extra_pages = (need_end - end_mem + 65_535) >> 16;
            if memory_grow(0, extra_pages) == usize::MAX {
                return 0;
            }
        }
        IN_CAP = aligned_in;
        OUT_BASE = IN_BASE + aligned_in;
        OUT_CAP = (memory_size(0) << 16) - OUT_BASE;
    }
    IN_BASE
}

#[no_mangle]
pub unsafe extern "C" fn get_out_ptr() -> usize {
    OUT_BASE
}

#[inline(always)]
unsafe fn ensure_out(need_total: usize) -> bool {
    if need_total <= OUT_CAP {
        return true;
    }
    if EXT_TRACE_BASE != 0 {
        return false;
    }
    let cur_end = memory_size(0) << 16;
    let target_end = OUT_BASE + need_total;
    if target_end > cur_end {
        let extra = core::cmp::max(target_end - cur_end, 262_144);
        let pages = (extra + 65_535) >> 16;
        if memory_grow(0, pages) == usize::MAX {
            return false;
        }
    }
    OUT_CAP = (memory_size(0) << 16) - OUT_BASE;
    need_total <= OUT_CAP
}

// Ultra-fast branch-minimal SIMD128 equality using v128_any_true(v128_xor) + overlapping tail loads
#[inline(always)]
unsafe fn slice_eq_ptr(pa: *const u8, pb: *const u8, n: usize) -> bool {
    if n >= 16 {
        let mut i = 0usize;
        while i + 16 < n {
            let va = v128_load(pa.add(i) as *const v128);
            let vb = v128_load(pb.add(i) as *const v128);
            if v128_any_true(v128_xor(va, vb)) {
                return false;
            }
            i += 16;
        }
        let va = v128_load(pa.add(n - 16) as *const v128);
        let vb = v128_load(pb.add(n - 16) as *const v128);
        return !v128_any_true(v128_xor(va, vb));
    }
    if n >= 8 {
        return (pa as *const u64).read_unaligned() == (pb as *const u64).read_unaligned()
            && (pa.add(n - 8) as *const u64).read_unaligned() == (pb.add(n - 8) as *const u64).read_unaligned();
    }
    if n >= 4 {
        return (pa as *const u32).read_unaligned() == (pb as *const u32).read_unaligned()
            && (pa.add(n - 4) as *const u32).read_unaligned() == (pb.add(n - 4) as *const u32).read_unaligned();
    }
    if n == 0 {
        return true;
    }
    *pa == *pb && *pa.add(n >> 1) == *pb.add(n >> 1) && *pa.add(n - 1) == *pb.add(n - 1)
}

// Fast 64-bit word hash with overlapping tail (zero byte-by-byte loop)
#[inline(always)]
unsafe fn hash_bytes_ptr(p: *const u8, n: usize) -> u32 {
    let mut h: u64 = (n as u64).wrapping_mul(0x9e3779b97f4a7c15);
    if n >= 8 {
        let mut i = 0usize;
        while i + 8 < n {
            let w = (p.add(i) as *const u64).read_unaligned();
            h = (h ^ w).wrapping_mul(0x517cc1b727220a95);
            i += 8;
        }
        let tail = (p.add(n - 8) as *const u64).read_unaligned();
        h = (h ^ tail).wrapping_mul(0xbf58476d1ce4e5b9);
    } else if n >= 4 {
        let w = ((p as *const u32).read_unaligned() as u64)
            | (((p.add(n - 4) as *const u32).read_unaligned() as u64) << 32);
        h = (h ^ w).wrapping_mul(0xbf58476d1ce4e5b9);
    } else if n > 0 {
        let w = (*p as u64) | ((*p.add(n >> 1) as u64) << 8) | ((*p.add(n - 1) as u64) << 16);
        h = (h ^ w).wrapping_mul(0xbf58476d1ce4e5b9);
    }
    h ^= h >> 32;
    h = h.wrapping_mul(0x94d049bb133111eb);
    (h ^ (h >> 32)) as u32
}

#[inline(always)]
unsafe fn write_u32_ascii(out: *mut u8, mut at: usize, mut v: usize) -> usize {
    if v == 0 {
        *out.add(at) = b'0';
        return at + 1;
    }
    let mut tmp = [0u8; 16];
    let mut k = 0usize;
    while v > 0 {
        *tmp.get_unchecked_mut(k) = b'0' + (v % 10) as u8;
        v /= 10;
        k += 1;
    }
    while k > 0 {
        k -= 1;
        *out.add(at) = *tmp.get_unchecked(k);
        at += 1;
    }
    at
}

#[inline(always)]
unsafe fn write_bytes(out: *mut u8, at: usize, src: &[u8]) -> usize {
    core::ptr::copy_nonoverlapping(src.as_ptr(), out.add(at), src.len());
    at + src.len()
}

#[inline(always)]
unsafe fn write_patch_line_json(
    out: *mut u8,
    mut at: usize,
    op: u8,
    line_ptr: *const u8,
    line_len: usize,
    is_bare: bool,
) -> usize {
    *out.add(at) = op;
    at += 1;
    core::ptr::copy_nonoverlapping(line_ptr, out.add(at), line_len);
    at += line_len;
    if is_bare {
        core::ptr::copy_nonoverlapping(b"\\n%\\n".as_ptr(), out.add(at), 5);
        at += 5;
    }
    at
}

#[inline(always)]
fn skip_ws(buf: &[u8], mut pos: usize) -> usize {
    let n = buf.len();
    while pos < n {
        match buf[pos] {
            b' ' | b'\n' | b'\r' | b'\t' => pos += 1,
            _ => break,
        }
    }
    pos
}

fn skip_json_string(buf: &[u8], mut pos: usize) -> usize {
    let n = buf.len();
    while pos < n {
        let b = buf[pos];
        if b == b'"' {
            return pos + 1;
        }
        if b == b'\\' {
            if pos + 1 >= n {
                return usize::MAX;
            }
            let esc = buf[pos + 1];
            match esc {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => pos += 2,
                b'u' => {
                    if pos + 6 > n {
                        return usize::MAX;
                    }
                    for k in 2..6 {
                        if !buf[pos + k].is_ascii_hexdigit() {
                            return usize::MAX;
                        }
                    }
                    pos += 6;
                }
                _ => return usize::MAX,
            }
            continue;
        }
        if b < 0x20 {
            return usize::MAX;
        }
        pos += 1;
    }
    usize::MAX
}

// Single-pass SIMD128 JSON string scanner + canonical escape validator + \n line tokenizer.
// Uses v128_any_true instead of 3x u8x16_bitmask on the hot path (~3x faster on ARM64 & x86-64).
unsafe fn scan_json_str_tokenize(
    ptr: *const u8,
    in_len: usize,
    start: usize,
    offs: *mut u32,
) -> Option<(usize, usize, bool)> {
    *offs = start as u32;
    let mut count = 0usize;
    let mut i = start;

    let splat_20 = i8x16_splat(0x20);
    let splat_bs = u8x16_splat(b'\\');
    let splat_qt = u8x16_splat(b'"');

    'simd: while i + 17 <= in_len && count + 16 < MAX_LINES {
        let v = v128_load(ptr.add(i) as *const v128);
        let eq_bs = u8x16_eq(v, splat_bs);
        let eq_qt = u8x16_eq(v, splat_qt);
        let is_bad = i8x16_lt(v, splat_20);
        let qt_or_bad = v128_or(eq_qt, is_bad);

        // Common non-quote path (99.999% predicted taken; avoids 50/50 branch mispredict on eq_bs)
        if !v128_any_true(qt_or_bad) {
            let mut bs = u8x16_bitmask(eq_bs) as u32;
            while bs != 0 {
                let tz = bs.trailing_zeros() as usize;
                let p = i + tz;
                let esc = *ptr.add(p + 1);
                if esc == b'n' || esc == b'r' {
                    *offs.add(count + 1) = (p + 2) as u32;
                    count += (esc == b'n') as usize;
                    bs &= bs - 1;
                } else if esc == b't' || esc == b'b' || esc == b'f' {
                    bs &= bs - 1;
                } else if esc == b'\\' || esc == b'"' {
                    if tz < 15 {
                        bs &= !(3u32 << tz);
                    } else {
                        i = p + 2;
                        continue 'simd;
                    }
                } else {
                    return None;
                }
            }
            i += 16;
            continue;
        }

        // Rare path: chunk contains '"' (either closing quote or escaped \") or bad byte
        let bs_mask = u8x16_bitmask(eq_bs) as u32;
        let qt_mask = u8x16_bitmask(eq_qt) as u32;
        let bad_mask = u8x16_bitmask(is_bad) as u32;
        let mut sp = bs_mask | qt_mask;

        while sp != 0 {
            let tz = sp.trailing_zeros() as usize;
            let p = i + tz;
            if ((qt_mask >> tz) & 1) != 0 {
                if (bad_mask & ((1u32 << tz) - 1)) != 0 {
                    return None;
                }
                let mut bare = false;
                if (*offs.add(count) as usize) < p {
                    count += 1;
                    *offs.add(count) = p as u32;
                    bare = true;
                }
                return Some((p, count, bare));
            }
            let esc = *ptr.add(p + 1);
            if esc == b'n' {
                count += 1;
                *offs.add(count) = (p + 2) as u32;
            } else if esc != b'r'
                && esc != b'\\'
                && esc != b'"'
                && esc != b't'
                && esc != b'b'
                && esc != b'f'
            {
                return None;
            }
            if tz < 15 {
                sp &= !(3u32 << tz);
            } else {
                if bad_mask != 0 {
                    return None;
                }
                i = p + 2;
                continue 'simd;
            }
        }
        if bad_mask != 0 {
            return None;
        }
        i += 16;
    }

    while i < in_len {
        let b = *ptr.add(i);
        if b < 0x20 || b >= 0x80 {
            return None;
        }
        if b == b'"' {
            let mut bare = false;
            if (*offs.add(count) as usize) < i {
                if count + 1 >= MAX_LINES {
                    return None;
                }
                count += 1;
                *offs.add(count) = i as u32;
                bare = true;
            }
            return Some((i, count, bare));
        }
        if b == b'\\' {
            if i + 1 >= in_len {
                return None;
            }
            let esc = *ptr.add(i + 1);
            if esc == b'n' {
                if count + 1 >= MAX_LINES {
                    return None;
                }
                count += 1;
                *offs.add(count) = (i + 2) as u32;
            } else if esc != b'r'
                && esc != b'\\'
                && esc != b'"'
                && esc != b't'
                && esc != b'b'
                && esc != b'f'
            {
                return None;
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    None
}

unsafe fn small_gap_edits(a: &[u16], b: &[u16]) -> usize {
    let mut p = 0usize;
    let na = a.len();
    let nb = b.len();
    while p < na && p < nb && *a.get_unchecked(p) == *b.get_unchecked(p) {
        p += 1;
    }
    let mut s = 0usize;
    while s < na - p && s < nb - p && *a.get_unchecked(na - 1 - s) == *b.get_unchecked(nb - 1 - s) {
        s += 1;
    }
    let a = &a[p..na - s];
    let b = &b[p..nb - s];
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return n + m;
    }
    if n == 1 && m == 1 {
        return 2;
    }
    if n == 1 {
        let x = *a.get_unchecked(0);
        for j in 0..m {
            if *b.get_unchecked(j) == x {
                return m - 1;
            }
        }
        return m + 1;
    }
    if m == 1 {
        let y = *b.get_unchecked(0);
        for i in 0..n {
            if *a.get_unchecked(i) == y {
                return n - 1;
            }
        }
        return n + 1;
    }
    let max_d = n + m;
    if max_d > 256 {
        return max_d;
    }
    let off = (max_d + 2) as isize;
    let v = &mut *(&raw mut GAP_V);
    *v.get_unchecked_mut(off as usize) = 0;
    let mut prev_min = 0isize;
    let mut prev_max = 0isize;
    for d in 1..=max_d {
        let di = d as isize;
        let mut k = -di;
        let mut next_min = isize::MAX;
        let mut next_max = isize::MIN;
        while k <= di {
            let km1 = k - 1;
            let kp1 = k + 1;
            let rx = if km1 >= prev_min && km1 <= prev_max { *v.get_unchecked((off + km1) as usize) } else { -1 };
            let ax = if kp1 >= prev_min && kp1 <= prev_max { *v.get_unchecked((off + kp1) as usize) } else { -1 };
            let dx = if rx >= 0 && (rx as usize) < n { rx + 1 } else { -1 };
            let ix = if ax >= 0 && (ax as isize - k) <= (m as isize) { ax } else { -1 };
            if dx < 0 && ix < 0 {
                *v.get_unchecked_mut((off + k) as usize) = -1;
            } else {
                let mut x = (if dx >= ix { dx } else { ix }) as usize;
                let mut y = (x as isize - k) as usize;
                while x < n && y < m && *a.get_unchecked(x) == *b.get_unchecked(y) {
                    x += 1;
                    y += 1;
                }
                if x >= n && y >= m {
                    return d;
                }
                *v.get_unchecked_mut((off + k) as usize) = x as i16;
                if k < next_min { next_min = k; }
                if k > next_max { next_max = k; }
            }
            k += 2;
        }
        prev_min = next_min;
        prev_max = next_max;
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
    if *n_runs >= 32_764 {
        return false;
    }
    run_kind[*n_runs] = kind;
    run_cnt[*n_runs] = cnt;
    *n_runs += 1;
    true
}

// Ultra-fast L1-resident Myers for small cap_d <= 32 (zero per-call initialization, handles ~98.5% of segments!)
unsafe fn solve_myers_small(
    old_ptr: *const u16,
    new_ptr: *const u16,
    sn: usize,
    sm: usize,
    cap_d: usize,
    n_runs: &mut usize,
) -> bool {
    let v = &mut *(&raw mut SMALL_V);
    let d_k_min = &mut *(&raw mut SMALL_DK_MIN);
    let d_state_off = &mut *(&raw mut SMALL_DOFF);
    let trace_x = &mut *(&raw mut SMALL_TX);
    let trace_del = &mut *(&raw mut SMALL_TDEL);

    *v.get_unchecked_mut(SMALL_OFF as usize) = 0;
    let mut prev_k_min: isize = 0;
    let mut prev_k_max: isize = 0;
    let mut state_cursor: usize = 0;
    let target_k = (sn as isize) - (sm as isize);

    let mut final_d = 0usize;
    let mut final_k = 0isize;

    'search: for d in 1..=cap_d {
        let di = d as isize;
        let rem = (cap_d - d) as isize;
        let mut search_k_min = core::cmp::max(prev_k_min - 1, target_k - rem);
        let mut search_k_max = core::cmp::min(prev_k_max + 1, target_k + rem);
        if ((search_k_min ^ di) & 1) != 0 {
            search_k_min += 1;
        }
        if ((search_k_max ^ di) & 1) != 0 {
            search_k_max -= 1;
        }
        if search_k_min > search_k_max {
            return false;
        }

        *d_k_min.get_unchecked_mut(d) = search_k_min as i32;
        *d_state_off.get_unchecked_mut(d) = state_cursor as u16;

        let mut next_k_min = isize::MAX;
        let mut next_k_max = isize::MIN;

        let mut k = search_k_min;
        let mut step_idx = 0usize;
        while k <= search_k_max {
            let km1 = k - 1;
            let kp1 = k + 1;
            let rx = if km1 >= prev_k_min && km1 <= prev_k_max {
                *v.get_unchecked((SMALL_OFF + km1) as usize)
            } else {
                -1
            };
            let ax = if kp1 >= prev_k_min && kp1 <= prev_k_max {
                *v.get_unchecked((SMALL_OFF + kp1) as usize)
            } else {
                -1
            };

            let del_x = if rx >= 0 && (rx as usize) < sn { rx + 1 } else { -1 };
            let ins_x = if ax >= 0 && (ax as isize - k) <= (sm as isize) { ax } else { -1 };

            if del_x < 0 && ins_x < 0 {
                *v.get_unchecked_mut((SMALL_OFF + k) as usize) = -1;
            } else {
                let took_del = del_x >= ins_x;
                let start_x = (if took_del { del_x } else { ins_x }) as usize;
                let start_y = (start_x as isize - k) as usize;
                let sidx = state_cursor + step_idx;
                *trace_x.get_unchecked_mut(sidx) = start_x as u16;
                *trace_del.get_unchecked_mut(sidx) = took_del as u8;

                let mut x = start_x;
                let mut y = start_y;
                while x + 8 <= sn && y + 8 <= sm {
                    let va = v128_load(old_ptr.add(x) as *const v128);
                    let vb = v128_load(new_ptr.add(y) as *const v128);
                    if v128_any_true(v128_xor(va, vb)) {
                        break;
                    }
                    x += 8;
                    y += 8;
                }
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
                *v.get_unchecked_mut((SMALL_OFF + k) as usize) = x as i32;
                if k < next_k_min {
                    next_k_min = k;
                }
                if k > next_k_max {
                    next_k_max = k;
                }
            }
            k += 2;
            step_idx += 1;
        }
        state_cursor += step_idx;
        if next_k_min > next_k_max {
            return false;
        }
        prev_k_min = next_k_min;
        prev_k_max = next_k_max;
    }

    if final_d == 0 {
        return false;
    }

    let run_kind = &mut *(&raw mut RUN_KIND);
    let run_cnt = &mut *(&raw mut RUN_CNT);
    let rev_base = *n_runs + 2;
    if rev_base + final_d * 2 + 4 >= 32_768 {
        return false;
    }
    let mut cur = rev_base;
    let mut cur_x = sn;
    let mut cur_k = final_k;
    for d in (1..=final_d).rev() {
        let s_idx = (*d_state_off.get_unchecked(d) as usize) + (((cur_k - *d_k_min.get_unchecked(d) as isize) >> 1) as usize);
        let start_x = *trace_x.get_unchecked(s_idx) as usize;
        let took_del = *trace_del.get_unchecked(s_idx) != 0;
        let snake = cur_x - start_x;
        if snake > 0 {
            *run_kind.get_unchecked_mut(cur) = 0;
            *run_cnt.get_unchecked_mut(cur) = snake as u16;
            cur += 1;
        }
        let kind = if took_del { 1u8 } else { 2u8 };
        if cur > rev_base && *run_kind.get_unchecked(cur - 1) == kind {
            *run_cnt.get_unchecked_mut(cur - 1) += 1;
        } else {
            *run_kind.get_unchecked_mut(cur) = kind;
            *run_cnt.get_unchecked_mut(cur) = 1;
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
        *run_kind.get_unchecked_mut(cur) = 0;
        *run_cnt.get_unchecked_mut(cur) = cur_x as u16;
        cur += 1;
    }
    run_kind[rev_base..cur].reverse();
    run_cnt[rev_base..cur].reverse();
    for idx in rev_base..cur {
        let knd = *run_kind.get_unchecked(idx);
        let cnt = *run_cnt.get_unchecked(idx);
        if !push_run(run_kind, run_cnt, n_runs, knd, cnt) {
            return false;
        }
    }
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
    let run_kind = &mut *(&raw mut RUN_KIND);
    let run_cnt = &mut *(&raw mut RUN_CNT);

    let mut sb_o = o_base;
    let mut sb_n = n_base;
    while sb_o + 4 <= o_end && sb_n + 4 <= n_end {
        let wa = (old_id.as_ptr().add(sb_o) as *const u64).read_unaligned();
        let wb = (new_id.as_ptr().add(sb_n) as *const u64).read_unaligned();
        if wa != wb {
            break;
        }
        sb_o += 4;
        sb_n += 4;
    }
    while sb_o < o_end && sb_n < n_end && *old_id.get_unchecked(sb_o) == *new_id.get_unchecked(sb_n) {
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

    let old_ptr = old_id.as_ptr().add(sb_o);
    let new_ptr = new_id.as_ptr().add(sb_n);

    if cap_d <= SMALL_MAX {
        return solve_myers_small(old_ptr, new_ptr, sn, sm, cap_d, n_runs);
    }

    let arena_ptr = (&raw mut SCRATCH.0) as *mut u8;
    let seg_seen_n = core::slice::from_raw_parts_mut(arena_ptr as *mut u16, MAX_LINES + 8);
    let seg_seen_o = core::slice::from_raw_parts_mut(arena_ptr.add(100_016) as *mut u16, MAX_LINES + 8);
    let loc_po = core::slice::from_raw_parts_mut(arena_ptr.add(200_032) as *mut u16, MAX_LINES + 8);
    let loc_pn = core::slice::from_raw_parts_mut(arena_ptr.add(300_048) as *mut u16, MAX_LINES + 8);
    let v = core::slice::from_raw_parts_mut(arena_ptr.add(400_064) as *mut i32, 16_400);
    let d_k_min = core::slice::from_raw_parts_mut(arena_ptr.add(465_664) as *mut i32, 8_208);
    let d_state_off = core::slice::from_raw_parts_mut(arena_ptr.add(498_496) as *mut u32, 8_208);
    let mut trace_del_ptr = arena_ptr.add(531_328) as *mut u32;
    let mut trace_x_ptr = arena_ptr.add(539_520) as *mut u16;
    let mut trace_cap = ARENA_STATES;

    if !CASE_SEEN_INIT {
        let z_len = CASE_NUM_UNIQUE + 2;
        core::ptr::write_bytes(seg_seen_n.as_mut_ptr(), 0, z_len);
        core::ptr::write_bytes(seg_seen_o.as_mut_ptr(), 0, z_len);
        SEG_GEN = 1;
        CASE_SEEN_INIT = true;
    } else {
        SEG_GEN = SEG_GEN.wrapping_add(1);
        if SEG_GEN == 0 {
            let z_len = CASE_NUM_UNIQUE + 2;
            core::ptr::write_bytes(seg_seen_n.as_mut_ptr(), 0, z_len);
            core::ptr::write_bytes(seg_seen_o.as_mut_ptr(), 0, z_len);
            SEG_GEN = 1;
        }
    }
    let gen = SEG_GEN;
    for j in 0..sm {
        let id = *new_ptr.add(j);
        if id != u16::MAX {
            *seg_seen_n.get_unchecked_mut(id as usize) = gen;
        }
    }
    for i in 0..sn {
        let id = *old_ptr.add(i);
        if id != 0 {
            *seg_seen_o.get_unchecked_mut(id as usize) = gen;
        }
    }
    *loc_po.get_unchecked_mut(sn) = 0;
    for x in (0..sn).rev() {
        let id = *old_ptr.add(x);
        let dead = id == 0 || *seg_seen_n.get_unchecked(id as usize) != gen;
        *loc_po.get_unchecked_mut(x) = *loc_po.get_unchecked(x + 1) + (dead as u16);
    }
    *loc_pn.get_unchecked_mut(sm) = 0;
    for y in (0..sm).rev() {
        let id = *new_ptr.add(y);
        let dead = id == u16::MAX || *seg_seen_o.get_unchecked(id as usize) != gen;
        *loc_pn.get_unchecked_mut(y) = *loc_pn.get_unchecked(y + 1) + (dead as u16);
    }

    v[V_OFFSET as usize] = 0;
    let mut prev_k_min: isize = 0;
    let mut prev_k_max: isize = 0;
    let mut state_cursor: usize = 0;

    let mut final_d: usize = 0;
    let mut final_k: isize = 0;
    let target_k = (sn as isize) - (sm as isize);
    let parity_target = (sn + sm) & 1;

    'search: for d in 1..=cap_d {
        let di = d as isize;
        let rem = (cap_d - d) as isize;
        let mut search_k_min = core::cmp::max(prev_k_min - 1, target_k - rem);
        let mut search_k_max = core::cmp::min(prev_k_max + 1, target_k + rem);
        if ((search_k_min ^ di) & 1) != 0 {
            search_k_min += 1;
        }
        if ((search_k_max ^ di) & 1) != 0 {
            search_k_max -= 1;
        }
        if search_k_min > search_k_max {
            return false;
        }
        let num_k = (((search_k_max - search_k_min) >> 1) + 1) as usize;
        let aligned_k = (num_k + 31) & !31;
        if state_cursor + aligned_k > trace_cap {
            if trace_cap == ARENA_STATES {
                if EXT_TRACE_BASE == 0 {
                    let cur_pages = memory_size(0);
                    if memory_grow(0, 102) == usize::MAX {
                        return false;
                    }
                    EXT_TRACE_BASE = cur_pages << 16;
                }
                let new_del_ptr = EXT_TRACE_BASE as *mut u32;
                let new_x_ptr = (EXT_TRACE_BASE + 393_216) as *mut u16;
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
        core::ptr::write_bytes(trace_del_ptr.add(word_start), 0, word_cnt);

        let mut next_k_min = isize::MAX;
        let mut next_k_max = isize::MIN;

        let mut k = search_k_min;
        let mut step_idx = 0usize;
        while k <= search_k_max {
            let km1 = k - 1;
            let kp1 = k + 1;
            let rx = if km1 >= prev_k_min && km1 <= prev_k_max {
                *v.get_unchecked((V_OFFSET + km1) as usize)
            } else {
                -1
            };
            let ax = if kp1 >= prev_k_min && kp1 <= prev_k_max {
                *v.get_unchecked((V_OFFSET + kp1) as usize)
            } else {
                -1
            };

            let del_x = if rx >= 0 && (rx as usize) < sn { rx + 1 } else { -1 };
            let ins_x = if ax >= 0 && (ax as isize - k) <= (sm as isize) { ax } else { -1 };

            if del_x < 0 && ins_x < 0 {
                *v.get_unchecked_mut((V_OFFSET + k) as usize) = -1;
            } else {
                let took_del = del_x >= ins_x;
                let start_x = (if took_del { del_x } else { ins_x }) as usize;
                let start_y = (start_x as isize - k) as usize;

                let po = *loc_po.get_unchecked(start_x) as isize;
                let pn = *loc_pn.get_unchecked(start_y) as isize;
                let mo = (sn - start_x) as isize - po;
                let mn = (sm - start_y) as isize - pn;
                let mut h = (po + pn + (mo - mn).abs()) as usize;
                if ((d + h) & 1) != parity_target {
                    h += 1;
                }

                if d + h > cap_d {
                    *v.get_unchecked_mut((V_OFFSET + k) as usize) = -1;
                } else {
                    let sidx = state_cursor + step_idx;
                    *trace_x_ptr.add(sidx) = start_x as u16;
                    if took_del {
                        *trace_del_ptr.add(sidx >> 5) |= 1u32 << (sidx & 31);
                    }

                    let mut x = start_x;
                    let mut y = start_y;
                    while x + 8 <= sn && y + 8 <= sm {
                        let va = v128_load(old_ptr.add(x) as *const v128);
                        let vb = v128_load(new_ptr.add(y) as *const v128);
                        if v128_any_true(v128_xor(va, vb)) {
                            break;
                        }
                        x += 8;
                        y += 8;
                    }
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

                    *v.get_unchecked_mut((V_OFFSET + k) as usize) = x as i32;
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
    if rev_base + final_d * 2 + 4 >= 32_768 {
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

    let scratch_u16 = (&raw mut SCRATCH.0) as *mut u16;
    let tail_idx = core::slice::from_raw_parts_mut(scratch_u16, MAX_LINES + 4);
    let tail_val = core::slice::from_raw_parts_mut(scratch_u16.add(MAX_LINES + 4), MAX_LINES + 4);
    let prev = core::slice::from_raw_parts_mut(scratch_u16.add(2 * (MAX_LINES + 4)), MAX_LINES + 4);
    let seq = &mut *(&raw mut LIS_SEQ);
    let mut lis_len = 0usize;

    for a in 0..n_anc {
        let y = *anc_y.get_unchecked(a);
        if lis_len == 0 || y > *tail_val.get_unchecked(lis_len - 1) {
            *prev.get_unchecked_mut(a) = if lis_len > 0 { *tail_idx.get_unchecked(lis_len - 1) } else { u16::MAX };
            *tail_idx.get_unchecked_mut(lis_len) = a as u16;
            *tail_val.get_unchecked_mut(lis_len) = y;
            lis_len += 1;
            continue;
        }
        let mut lo = 0usize;
        let mut hi = lis_len;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if *tail_val.get_unchecked(mid) < y {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        *prev.get_unchecked_mut(a) = if lo > 0 { *tail_idx.get_unchecked(lo - 1) } else { u16::MAX };
        *tail_idx.get_unchecked_mut(lo) = a as u16;
        *tail_val.get_unchecked_mut(lo) = y;
    }

    let mut cur = *tail_idx.get_unchecked(lis_len - 1);
    for k in (0..lis_len).rev() {
        *seq.get_unchecked_mut(k) = cur;
        cur = *prev.get_unchecked(cur as usize);
    }

    // Note: P_OLD[i] = dead count in [0..i), P_NEW[j] = dead count in [0..j) (prefix sums!)
    let p_old = &*(&raw const P_OLD);
    let p_new = &*(&raw const P_NEW);
    let uniq_old = &*(&raw const UNIQ_OLD);
    let old_last_new1 = &*(&raw const OLD_LAST_NEW1);
    let new_last_old1 = &*(&raw const NEW_LAST_OLD1);

    let is_uniq_old = |idx: usize| -> bool { ((*uniq_old.get_unchecked(idx >> 5) >> (idx & 31)) & 1) != 0 };

    let mut seg_ox = 0usize;
    let mut seg_oy = 0usize;
    let mut seg_u = 0usize;
    let mut gap_px = 0usize;
    let mut gap_py = 0usize;

    let mut k = 0usize;
    while k < lis_len {
        let idx0 = *seq.get_unchecked(k) as usize;
        let ox = *anc_x.get_unchecked(idx0) as usize;
        let oy = *anc_y.get_unchecked(idx0) as usize;

        if ox < gap_px || oy < gap_py {
            k += 1;
            continue;
        }

        let mut sx = ox;
        let mut sy = oy;
        while sx > gap_px && sy > gap_py && *old_id.get_unchecked(sx - 1) == *new_id.get_unchecked(sy - 1) {
            sx -= 1;
            sy -= 1;
        }
        let mut w = 1usize;
        while sx + w < n_mid && sy + w < m_mid && *old_id.get_unchecked(sx + w) == *new_id.get_unchecked(sy + w) {
            w += 1;
        }

        let dn = sx - gap_px;
        let dm = sy - gap_py;
        let pure_dead_gap = (dn > 0 || dm > 0)
            && ((*p_old.get_unchecked(sx) - *p_old.get_unchecked(gap_px)) as usize == dn)
            && ((*p_new.get_unchecked(sy) - *p_new.get_unchecked(gap_py)) as usize == dm);
        let gap_u = if pure_dead_gap {
            dn + dm
        } else if dn > 0 || dm > 0 {
            small_gap_edits(&old_id[gap_px..sx], &new_id[gap_py..sy])
        } else {
            0
        };
        let cand_u = seg_u + gap_u;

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
                let po1 = (*p_old.get_unchecked(sx) - *p_old.get_unchecked(seg_ox)) as usize;
                let pn1 = (*p_new.get_unchecked(sy) - *p_new.get_unchecked(seg_oy)) as usize;
                let ub_above = (n1 - po1) - m11;
                let ub_below = (m1 - pn1) - m11;

                let ok_above = if uniq_1 > ub_above {
                    true
                } else if uniq_1 <= r_1 {
                    false
                } else {
                    let thresh_n = my as u16;
                    let lim_o = (uniq_1 - r_1) as isize;
                    let mut max_ex = 0isize;
                    let mut c_cross = 0isize;
                    let mut u_lis = 0isize;
                    let mut cur_y0 = sy;
                    let mut r_ptr = k;
                    while r_ptr > 0 && (*anc_x.get_unchecked(*seq.get_unchecked(r_ptr - 1) as usize) as usize) >= sx {
                        r_ptr -= 1;
                    }
                    let mut x0 = sx;
                    while x0 > seg_ox {
                        x0 -= 1;
                        if *old_last_new1.get_unchecked(x0) > thresh_n {
                            c_cross += 1;
                        }
                        if r_ptr > 0 {
                            let ai = *seq.get_unchecked(r_ptr - 1) as usize;
                            let ax = *anc_x.get_unchecked(ai) as usize;
                            let ay = *anc_y.get_unchecked(ai) as usize;
                            if ax == x0 && ax >= seg_ox && ay >= seg_oy && ay < sy {
                                r_ptr -= 1;
                                u_lis += 1;
                                cur_y0 = ay;
                            }
                        }
                        let ex = if u_lis == 0 {
                            c_cross
                        } else {
                            let pn_tail = (*p_new.get_unchecked(sy) - *p_new.get_unchecked(cur_y0)) as isize;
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
                        while r_ptr > 0 && (*anc_y.get_unchecked(*seq.get_unchecked(r_ptr - 1) as usize) as usize) >= sy {
                            r_ptr -= 1;
                        }
                        let mut y0 = sy;
                        while y0 > seg_oy {
                            y0 -= 1;
                            if *new_last_old1.get_unchecked(y0) > thresh_o {
                                c_cross += 1;
                            }
                            if r_ptr > 0 {
                                let ai = *seq.get_unchecked(r_ptr - 1) as usize;
                                let ax = *anc_x.get_unchecked(ai) as usize;
                                let ay = *anc_y.get_unchecked(ai) as usize;
                                if ay == y0 && ay >= seg_oy && ax >= seg_ox && ax < sx {
                                    r_ptr -= 1;
                                    u_lis += 1;
                                    cur_x0 = ax;
                                }
                            }
                            let ex = if u_lis == 0 {
                                c_cross
                            } else {
                                let po_tail = (*p_old.get_unchecked(sx) - *p_old.get_unchecked(cur_x0)) as isize;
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
                    if seg_u == 0 && pure_dead_gap {
                        let run_kind = &mut *(&raw mut RUN_KIND);
                        let run_cnt = &mut *(&raw mut RUN_CNT);
                        if !push_run(run_kind, run_cnt, n_runs, 0, (gap_px - seg_ox) as u16)
                            || !push_run(run_kind, run_cnt, n_runs, 1, dn as u16)
                            || !push_run(run_kind, run_cnt, n_runs, 2, dm as u16)
                            || !push_run(run_kind, run_cnt, n_runs, 0, (mx - sx) as u16)
                        {
                            return false;
                        }
                    } else if !solve_myers_segment(seg_ox, mx, seg_oy, my, cand_u, n_runs) {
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

unsafe fn solve_one_case_json(
    in_ptr: *const u8,
    n: usize,
    m: usize,
    old_bare: bool,
    new_bare: bool,
    out_at: &mut usize,
) -> bool {
    let old_offs = &*(&raw const OLD_OFFS);
    let new_offs = &*(&raw const NEW_OFFS);

    let old_start = *old_offs.get_unchecked(0) as usize;
    let old_end = *old_offs.get_unchecked(n) as usize;
    let new_start = *new_offs.get_unchecked(0) as usize;
    let new_end = *new_offs.get_unchecked(m) as usize;

    let (prefix, suffix) = if (old_end - old_start) == (new_end - new_start)
        && slice_eq_ptr(in_ptr.add(old_start), in_ptr.add(new_start), old_end - old_start)
    {
        (n, 0usize)
    } else {
        let mut p = 0usize;
        while p < n && p < m {
            let as_ = *old_offs.get_unchecked(p) as usize;
            let ae = *old_offs.get_unchecked(p + 1) as usize;
            let bs = *new_offs.get_unchecked(p) as usize;
            let be = *new_offs.get_unchecked(p + 1) as usize;
            let al = ae - as_;
            if al != be - bs || !slice_eq_ptr(in_ptr.add(as_), in_ptr.add(bs), al) {
                break;
            }
            p += 1;
        }
        let mut s = 0usize;
        while s < n - p && s < m - p {
            let ai = n - 1 - s;
            let bi = m - 1 - s;
            let as_ = *old_offs.get_unchecked(ai) as usize;
            let ae = *old_offs.get_unchecked(ai + 1) as usize;
            let bs = *new_offs.get_unchecked(bi) as usize;
            let be = *new_offs.get_unchecked(bi + 1) as usize;
            let al = ae - as_;
            if al != be - bs || !slice_eq_ptr(in_ptr.add(as_), in_ptr.add(bs), al) {
                break;
            }
            s += 1;
        }
        (p, s)
    };

    let n_mid = n - prefix - suffix;
    let m_mid = m - prefix - suffix;

    if n_mid == 0 && m_mid == 0 {
        if !ensure_out(*out_at + 128) {
            return false;
        }
        let out = OUT_BASE as *mut u8;
        let mut at = *out_at;
        at = write_bytes(out, at, b"makefun-diff/1 old=");
        at = write_u32_ascii(out, at, n);
        at = write_bytes(out, at, b" new=");
        at = write_u32_ascii(out, at, m);
        at = write_bytes(out, at, b" hunks=0 deleted=0 inserted=0\\n");
        *out_at = at;
        return true;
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
        let mut ht_size = 1024usize;
        while ht_size < n_mid * 2 && ht_size < HT_SIZE {
            ht_size <<= 1;
        }
        let ht_mask = ht_size - 1;
        let scratch_ptr = (&raw mut SCRATCH.0) as *mut u8;
        let ht = core::slice::from_raw_parts_mut(scratch_ptr as *mut u32, ht_size);
        let meta = core::slice::from_raw_parts_mut(
            scratch_ptr.add(ht_size * 4) as *mut LineMeta,
            MAX_LINES + 4,
        );
        core::ptr::write_bytes(ht.as_mut_ptr(), 0, ht_size);

        let old_id = &mut *(&raw mut OLD_ID);
        let new_id = &mut *(&raw mut NEW_ID);

        let mut num_unique = 0usize;

        for i in 0..n_mid {
            let s_off = *old_offs.get_unchecked(prefix + i) as usize;
            let e_off = *old_offs.get_unchecked(prefix + i + 1) as usize;
            let sl_len = e_off - s_off;
            let sl_ptr = in_ptr.add(s_off);
            let h = hash_bytes_ptr(sl_ptr, sl_len);
            let tag = h & 0xFFFF_0000;
            let mut slot = (h as usize) & ht_mask;
            let assigned: u16;
            loop {
                let e = *ht.get_unchecked(slot);
                if e == 0 {
                    num_unique += 1;
                    if num_unique >= 65_534 {
                        return false;
                    }
                    let id = num_unique as u16;
                    *ht.get_unchecked_mut(slot) = tag | (id as u32);
                    *meta.get_unchecked_mut(num_unique) = LineMeta {
                        last_old: i as u16,
                        last_new: 0,
                        old_cnt: 1,
                        new_cnt: 0,
                    };
                    assigned = id;
                    break;
                }
                if (e & 0xFFFF_0000) == tag {
                    let id = (e & 0xFFFF) as usize;
                    let lm = &mut *meta.get_unchecked_mut(id);
                    let ri = prefix + (lm.last_old as usize);
                    let ro = *old_offs.get_unchecked(ri) as usize;
                    let rl = (*old_offs.get_unchecked(ri + 1) as usize) - ro;
                    if rl == sl_len && slice_eq_ptr(sl_ptr, in_ptr.add(ro), sl_len) {
                        lm.old_cnt = lm.old_cnt.saturating_add(1);
                        lm.last_old = i as u16;
                        assigned = id as u16;
                        break;
                    }
                }
                slot = (slot + 1) & ht_mask;
            }
            *old_id.get_unchecked_mut(i) = assigned;
        }

        let mut pred_o = 0usize;
        let mut j = 0usize;
        while j < m_mid {
            if j + 8 <= m_mid && pred_o + 8 <= n_mid {
                let os0 = *old_offs.get_unchecked(prefix + pred_o) as usize;
                let os8 = *old_offs.get_unchecked(prefix + pred_o + 8) as usize;
                let ns0 = *new_offs.get_unchecked(prefix + j) as usize;
                let ns8 = *new_offs.get_unchecked(prefix + j + 8) as usize;
                let span = os8 - os0;
                if span == ns8 - ns0 && slice_eq_ptr(in_ptr.add(os0), in_ptr.add(ns0), span) {
                    let ids = v128_load(old_id.as_ptr().add(pred_o) as *const v128);
                    v128_store(new_id.as_mut_ptr().add(j) as *mut v128, ids);
                    for t in 0..8usize {
                        let id0 = *old_id.get_unchecked(pred_o + t) as usize;
                        let lm = &mut *meta.get_unchecked_mut(id0);
                        lm.new_cnt = lm.new_cnt.saturating_add(1);
                        lm.last_new = (j + t) as u16;
                    }
                    pred_o += 8;
                    j += 8;
                    continue;
                }
            }

            let s_off = *new_offs.get_unchecked(prefix + j) as usize;
            let e_off = *new_offs.get_unchecked(prefix + j + 1) as usize;
            let sl_len = e_off - s_off;
            let sl_ptr = in_ptr.add(s_off);

            if pred_o < n_mid {
                let ps = *old_offs.get_unchecked(prefix + pred_o) as usize;
                let pe = *old_offs.get_unchecked(prefix + pred_o + 1) as usize;
                if pe - ps == sl_len && slice_eq_ptr(sl_ptr, in_ptr.add(ps), sl_len) {
                    let id0 = *old_id.get_unchecked(pred_o);
                    let lm = &mut *meta.get_unchecked_mut(id0 as usize);
                    lm.new_cnt = lm.new_cnt.saturating_add(1);
                    lm.last_new = j as u16;
                    *new_id.get_unchecked_mut(j) = id0;
                    pred_o += 1;
                    j += 1;
                    continue;
                }
                if pred_o + 1 < n_mid {
                    let ps2 = *old_offs.get_unchecked(prefix + pred_o + 1) as usize;
                    let pe2 = *old_offs.get_unchecked(prefix + pred_o + 2) as usize;
                    if pe2 - ps2 == sl_len && slice_eq_ptr(sl_ptr, in_ptr.add(ps2), sl_len) {
                        let id0 = *old_id.get_unchecked(pred_o + 1);
                        let lm = &mut *meta.get_unchecked_mut(id0 as usize);
                        lm.new_cnt = lm.new_cnt.saturating_add(1);
                        lm.last_new = j as u16;
                        *new_id.get_unchecked_mut(j) = id0;
                        pred_o += 2;
                        j += 1;
                        continue;
                    }
                }
            }

            let h = hash_bytes_ptr(sl_ptr, sl_len);
            let tag = h & 0xFFFF_0000;
            let mut slot = (h as usize) & ht_mask;
            let mut found = u16::MAX;
            loop {
                let e = *ht.get_unchecked(slot);
                if e == 0 {
                    break;
                }
                if (e & 0xFFFF_0000) == tag {
                    let id = (e & 0xFFFF) as usize;
                    let lm = &mut *meta.get_unchecked_mut(id);
                    let ri = prefix + (lm.last_old as usize);
                    let ro = *old_offs.get_unchecked(ri) as usize;
                    let rl = (*old_offs.get_unchecked(ri + 1) as usize) - ro;
                    if rl == sl_len && slice_eq_ptr(sl_ptr, in_ptr.add(ro), sl_len) {
                        lm.new_cnt = lm.new_cnt.saturating_add(1);
                        lm.last_new = j as u16;
                        found = id as u16;
                        pred_o = (lm.last_old as usize) + 1;
                        break;
                    }
                }
                slot = (slot + 1) & ht_mask;
            }
            *new_id.get_unchecked_mut(j) = found;
            j += 1;
        }

        // Fused forward pass: compute ANC_X/Y, UNIQ_OLD, OLD_LAST_NEW1, and prefix dead-count P_OLD
        let anc_x = &mut *(&raw mut ANC_X);
        let anc_y = &mut *(&raw mut ANC_Y);
        let uniq_old = &mut *(&raw mut UNIQ_OLD);
        let old_last_new1 = &mut *(&raw mut OLD_LAST_NEW1);
        let new_last_old1 = &mut *(&raw mut NEW_LAST_OLD1);
        let p_old = &mut *(&raw mut P_OLD);
        let p_new = &mut *(&raw mut P_NEW);
        let uniq_words = (n_mid + 31) >> 5;
        core::ptr::write_bytes(uniq_old.as_mut_ptr(), 0, uniq_words);

        let mut n_anc = 0usize;
        let mut po_acc = 0u16;
        *p_old.get_unchecked_mut(0) = 0;
        for i in 0..n_mid {
            let id = *old_id.get_unchecked(i) as usize;
            let lm = *meta.get_unchecked(id);
            if lm.new_cnt == 0 {
                *old_id.get_unchecked_mut(i) = 0;
                *old_last_new1.get_unchecked_mut(i) = 0;
                po_acc += 1;
            } else {
                *old_last_new1.get_unchecked_mut(i) = lm.last_new + 1;
                if lm.old_cnt == 1 && lm.new_cnt == 1 {
                    *uniq_old.get_unchecked_mut(i >> 5) |= 1u32 << (i & 31);
                    *anc_x.get_unchecked_mut(n_anc) = i as u16;
                    *anc_y.get_unchecked_mut(n_anc) = lm.last_new;
                    n_anc += 1;
                }
            }
            *p_old.get_unchecked_mut(i + 1) = po_acc;
        }

        // Fused forward pass: compute NEW_LAST_OLD1 and prefix dead-count P_NEW
        let mut pn_acc = 0u16;
        *p_new.get_unchecked_mut(0) = 0;
        for j in 0..m_mid {
            let fid = *new_id.get_unchecked(j);
            if fid == u16::MAX {
                *new_last_old1.get_unchecked_mut(j) = 0;
                pn_acc += 1;
            } else {
                *new_last_old1.get_unchecked_mut(j) = meta.get_unchecked(fid as usize).last_old + 1;
            }
            *p_new.get_unchecked_mut(j + 1) = pn_acc;
        }

        for pad in 0..4 {
            *old_id.get_unchecked_mut(n_mid + pad) = 0;
            *new_id.get_unchecked_mut(m_mid + pad) = u16::MAX;
        }

        CASE_NUM_UNIQUE = num_unique;
        CASE_SEEN_INIT = false;

        if !solve_all_segments(n_mid, m_mid, n_anc, &mut n_runs) {
            return false;
        }
    }

    if suffix > 0 && !push_run(run_kind, run_cnt, &mut n_runs, 0, suffix as u16) {
        return false;
    }

    let scratch_u16 = (&raw mut SCRATCH.0) as *mut u16;
    let chg_o = core::slice::from_raw_parts_mut(scratch_u16, 16_384);
    let chg_p = core::slice::from_raw_parts_mut(scratch_u16.add(16_384), 16_384);
    let chg_dels = core::slice::from_raw_parts_mut(scratch_u16.add(32_768), 16_384);
    let chg_ins = core::slice::from_raw_parts_mut(scratch_u16.add(49_152), 16_384);
    let hunk_start = core::slice::from_raw_parts_mut(scratch_u16.add(65_536), 16_384);

    let mut n_chg = 0usize;
    let mut o = 0usize;
    let mut p = 0usize;
    let mut deleted = 0usize;
    let mut inserted = 0usize;

    for r in 0..n_runs {
        let rk = *run_kind.get_unchecked(r);
        let rc = *run_cnt.get_unchecked(r) as usize;
        if rk == 0 {
            o += rc;
            p += rc;
            continue;
        }
        if n_chg == 0
            || (*chg_o.get_unchecked(n_chg - 1) as usize) + (*chg_dels.get_unchecked(n_chg - 1) as usize) != o
            || (*chg_p.get_unchecked(n_chg - 1) as usize) + (*chg_ins.get_unchecked(n_chg - 1) as usize) != p
        {
            if n_chg >= 16_380 {
                return false;
            }
            *chg_o.get_unchecked_mut(n_chg) = o as u16;
            *chg_p.get_unchecked_mut(n_chg) = p as u16;
            *chg_dels.get_unchecked_mut(n_chg) = 0;
            *chg_ins.get_unchecked_mut(n_chg) = 0;
            n_chg += 1;
        }
        if rk == 1 {
            *chg_dels.get_unchecked_mut(n_chg - 1) += rc as u16;
            o += rc;
            deleted += rc;
        } else {
            *chg_ins.get_unchecked_mut(n_chg - 1) += rc as u16;
            p += rc;
            inserted += rc;
        }
    }

    let mut n_hunks = 0usize;
    for i in 0..n_chg {
        if i == 0 {
            hunk_start[0] = 0;
            n_hunks = 1;
        } else {
            let prev_end_o = (*chg_o.get_unchecked(i - 1) as usize) + (*chg_dels.get_unchecked(i - 1) as usize);
            if (*chg_o.get_unchecked(i) as usize) - prev_end_o > 2 * CONTEXT {
                *hunk_start.get_unchecked_mut(n_hunks) = i as u16;
                n_hunks += 1;
            }
        }
    }
    *hunk_start.get_unchecked_mut(n_hunks) = n_chg as u16;

    let mut at = *out_at;
    if !ensure_out(at + 128) {
        return false;
    }
    let out = OUT_BASE as *mut u8;
    at = write_bytes(out, at, b"makefun-diff/1 old=");
    at = write_u32_ascii(out, at, n);
    at = write_bytes(out, at, b" new=");
    at = write_u32_ascii(out, at, m);
    at = write_bytes(out, at, b" hunks=");
    at = write_u32_ascii(out, at, n_hunks);
    at = write_bytes(out, at, b" deleted=");
    at = write_u32_ascii(out, at, deleted);
    at = write_bytes(out, at, b" inserted=");
    at = write_u32_ascii(out, at, inserted);
    at = write_bytes(out, at, b"\\n");

    for h in 0..n_hunks {
        let hs = *hunk_start.get_unchecked(h) as usize;
        let he = *hunk_start.get_unchecked(h + 1) as usize;
        let first_o = *chg_o.get_unchecked(hs) as usize;
        let first_p = *chg_p.get_unchecked(hs) as usize;
        let last_o = *chg_o.get_unchecked(he - 1) as usize;
        let last_p = *chg_p.get_unchecked(he - 1) as usize;
        let last_dels = *chg_dels.get_unchecked(he - 1) as usize;
        let last_ins = *chg_ins.get_unchecked(he - 1) as usize;

        let old_start_l = first_o.saturating_sub(CONTEXT);
        let new_start_l = first_p - (first_o - old_start_l);
        let after = core::cmp::min(CONTEXT, n - (last_o + last_dels));
        let old_end_l = last_o + last_dels + after;
        let new_end_l = last_p + last_ins + after;

        let old_span_bytes = (*old_offs.get_unchecked(old_end_l) - *old_offs.get_unchecked(old_start_l)) as usize;
        let new_span_bytes = (*new_offs.get_unchecked(new_end_l) - *new_offs.get_unchecked(new_start_l)) as usize;
        let hunk_lines = (old_end_l - old_start_l) + (new_end_l - new_start_l);
        let hunk_max_bytes = 64 + old_span_bytes + new_span_bytes + hunk_lines * 6 + 16;
        if !ensure_out(at + hunk_max_bytes) {
            return false;
        }
        let out = OUT_BASE as *mut u8;

        *out.add(at) = b'@';
        *out.add(at + 1) = b' ';
        at += 2;
        at = write_u32_ascii(out, at, old_start_l + 1);
        *out.add(at) = b' ';
        at += 1;
        at = write_u32_ascii(out, at, old_end_l - old_start_l);
        *out.add(at) = b' ';
        at += 1;
        at = write_u32_ascii(out, at, new_start_l + 1);
        *out.add(at) = b' ';
        at += 1;
        at = write_u32_ascii(out, at, new_end_l - new_start_l);
        at = write_bytes(out, at, b"\\n");

        let mut cur_o = old_start_l;
        for ci in hs..he {
            let co = *chg_o.get_unchecked(ci) as usize;
            let cp = *chg_p.get_unchecked(ci) as usize;
            let cd = *chg_dels.get_unchecked(ci) as usize;
            let cins = *chg_ins.get_unchecked(ci) as usize;

            while cur_o < co {
                let s0 = *old_offs.get_unchecked(cur_o) as usize;
                let s1 = *old_offs.get_unchecked(cur_o + 1) as usize;
                let bare = old_bare && (cur_o + 1 == n);
                at = write_patch_line_json(out, at, b'=', in_ptr.add(s0), s1 - s0, bare);
                cur_o += 1;
            }
            for di in 0..cd {
                let idx = co + di;
                let s0 = *old_offs.get_unchecked(idx) as usize;
                let s1 = *old_offs.get_unchecked(idx + 1) as usize;
                let bare = old_bare && (idx + 1 == n);
                at = write_patch_line_json(out, at, b'-', in_ptr.add(s0), s1 - s0, bare);
            }
            for ii in 0..cins {
                let idx = cp + ii;
                let s0 = *new_offs.get_unchecked(idx) as usize;
                let s1 = *new_offs.get_unchecked(idx + 1) as usize;
                let bare = new_bare && (idx + 1 == m);
                at = write_patch_line_json(out, at, b'+', in_ptr.add(s0), s1 - s0, bare);
            }
            cur_o = co + cd;
        }
        while cur_o < old_end_l {
            let s0 = *old_offs.get_unchecked(cur_o) as usize;
            let s1 = *old_offs.get_unchecked(cur_o + 1) as usize;
            let bare = old_bare && (cur_o + 1 == n);
            at = write_patch_line_json(out, at, b'=', in_ptr.add(s0), s1 - s0, bare);
            cur_o += 1;
        }
    }

    *out_at = at;
    true
}

#[no_mangle]
pub unsafe extern "C" fn solve_cases_json(in_len: usize) -> u32 {
    if IN_BASE == 0 || in_len > IN_CAP || OUT_BASE == 0 {
        return u32::MAX;
    }
    let in_ptr = IN_BASE as *const u8;
    let buf = core::slice::from_raw_parts(in_ptr, in_len);

    let mut pos = skip_ws(buf, 0);
    if pos >= in_len || buf[pos] != b'[' {
        return u32::MAX;
    }
    pos = skip_ws(buf, pos + 1);

    if !ensure_out(16) {
        return u32::MAX;
    }
    let mut out_at = 0usize;
    *(OUT_BASE as *mut u8).add(out_at) = b'[';
    out_at += 1;

    if pos < in_len && buf[pos] == b']' {
        pos = skip_ws(buf, pos + 1);
        if pos != in_len {
            return u32::MAX;
        }
        *(OUT_BASE as *mut u8).add(out_at) = b']';
        out_at += 1;
        return out_at as u32;
    }

    let old_offs_ptr = (&raw mut OLD_OFFS) as *mut u32;
    let new_offs_ptr = (&raw mut NEW_OFFS) as *mut u32;
    let mut case_idx = 0usize;

    loop {
        if pos >= in_len || buf[pos] != b'{' {
            return u32::MAX;
        }
        pos = skip_ws(buf, pos + 1);

        let mut seen_id = false;
        let mut seen_input = false;
        let mut old_n = 0usize;
        let mut new_n = 0usize;
        let mut old_bare = false;
        let mut new_bare = false;

        if pos < in_len && buf[pos] == b'}' {
            return u32::MAX;
        }

        loop {
            if pos >= in_len || buf[pos] != b'"' {
                return u32::MAX;
            }
            let ks = pos + 1;
            let ke = skip_json_string(buf, ks);
            if ke == usize::MAX {
                return u32::MAX;
            }
            let key = &buf[ks..ke - 1];
            pos = skip_ws(buf, ke);
            if pos >= in_len || buf[pos] != b':' {
                return u32::MAX;
            }
            pos = skip_ws(buf, pos + 1);

            if key == b"id" {
                if seen_id || pos >= in_len || buf[pos] != b'"' {
                    return u32::MAX;
                }
                seen_id = true;
                pos = skip_json_string(buf, pos + 1);
                if pos == usize::MAX {
                    return u32::MAX;
                }
            } else if key == b"input" {
                if seen_input || pos >= in_len || buf[pos] != b'{' {
                    return u32::MAX;
                }
                seen_input = true;
                pos = skip_ws(buf, pos + 1);
                let mut has_old = false;
                let mut has_new = false;

                loop {
                    if pos >= in_len || buf[pos] != b'"' {
                        return u32::MAX;
                    }
                    let iks = pos + 1;
                    let ike = skip_json_string(buf, iks);
                    if ike == usize::MAX {
                        return u32::MAX;
                    }
                    let ikey = &buf[iks..ike - 1];
                    pos = skip_ws(buf, ike);
                    if pos >= in_len || buf[pos] != b':' {
                        return u32::MAX;
                    }
                    pos = skip_ws(buf, pos + 1);
                    if pos >= in_len || buf[pos] != b'"' {
                        return u32::MAX;
                    }
                    if ikey == b"old" {
                        if has_old {
                            return u32::MAX;
                        }
                        match scan_json_str_tokenize(in_ptr, in_len, pos + 1, old_offs_ptr) {
                            Some((end_q, cnt, bare)) => {
                                old_n = cnt;
                                old_bare = bare;
                                pos = end_q + 1;
                                has_old = true;
                            }
                            None => return u32::MAX,
                        }
                    } else if ikey == b"new" {
                        if has_new {
                            return u32::MAX;
                        }
                        match scan_json_str_tokenize(in_ptr, in_len, pos + 1, new_offs_ptr) {
                            Some((end_q, cnt, bare)) => {
                                new_n = cnt;
                                new_bare = bare;
                                pos = end_q + 1;
                                has_new = true;
                            }
                            None => return u32::MAX,
                        }
                    } else {
                        return u32::MAX;
                    }
                    pos = skip_ws(buf, pos);
                    if pos >= in_len {
                        return u32::MAX;
                    }
                    if buf[pos] == b',' {
                        pos = skip_ws(buf, pos + 1);
                        continue;
                    }
                    if buf[pos] == b'}' {
                        pos += 1;
                        break;
                    }
                    return u32::MAX;
                }
                if !has_old || !has_new {
                    return u32::MAX;
                }
            } else {
                return u32::MAX;
            }

            pos = skip_ws(buf, pos);
            if pos >= in_len {
                return u32::MAX;
            }
            if buf[pos] == b',' {
                pos = skip_ws(buf, pos + 1);
                continue;
            }
            if buf[pos] == b'}' {
                pos += 1;
                break;
            }
            return u32::MAX;
        }

        if !seen_input {
            return u32::MAX;
        }

        if !ensure_out(out_at + 16) {
            return u32::MAX;
        }
        if case_idx > 0 {
            *(OUT_BASE as *mut u8).add(out_at) = b',';
            out_at += 1;
        }
        *(OUT_BASE as *mut u8).add(out_at) = b'"';
        out_at += 1;

        if !solve_one_case_json(in_ptr, old_n, new_n, old_bare, new_bare, &mut out_at) {
            return u32::MAX;
        }

        if !ensure_out(out_at + 4) {
            return u32::MAX;
        }
        *(OUT_BASE as *mut u8).add(out_at) = b'"';
        out_at += 1;
        case_idx += 1;

        pos = skip_ws(buf, pos);
        if pos >= in_len {
            return u32::MAX;
        }
        if buf[pos] == b',' {
            pos = skip_ws(buf, pos + 1);
            continue;
        }
        if buf[pos] == b']' {
            pos = skip_ws(buf, pos + 1);
            break;
        }
        return u32::MAX;
    }

    if pos != in_len {
        return u32::MAX;
    }
    if !ensure_out(out_at + 2) {
        return u32::MAX;
    }
    *(OUT_BASE as *mut u8).add(out_at) = b']';
    out_at += 1;
    out_at as u32
}
