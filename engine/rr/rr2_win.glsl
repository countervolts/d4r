// Where a 64-lane wave finds its window's tokens (rr2_x.comp, rr2_w.comp). A lane reads one token per 16-token slice: token
// inter(16 wv + col) lies at (WIN_LX, WIN_LY + WIN_DY(wv)) in the window, so the four slices' addresses differ by whole
// rows. A window inside the picture, nearly every one, takes one address and adds a scalar per slice; only a window that
// crosses an edge mirrors coordinates. Integer instructions of a 64-lane wave take two cycles each on RDNA4, and the four
// separate address computations were a tenth of the 32-channel stages' time.
// The window shift is even (runtime_rr2.inc r2Shift), so the position inside a 2 x 2 group is the same in every window.
#define WIN_LX ((col & 1u) | ((col >> 2u) << 1u))
#define WIN_LY (col & 2u)
#define WIN_DY(wv) (((wv) & 1u) + 4u * ((wv) >> 1u))
uint win_at[4];    // [slice]: the token's index in the level's picture times 8, a word index for a 32-channel plane
bool win_in[4];    // the token lies in the picture, not in the mirrored margin
void win_find(int x0, int y0, int ex, int ey)
{
    [[branch]] if (x0 >= 0 && y0 >= 0 && x0 + 8 <= ex && y0 + 8 <= ey) {
        const uint l = (WIN_LY != 0u ? 16u * uint(ex) : 0u) + 8u * WIN_LX;
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) { win_at[wv] = l + 8u * uint((y0 + int(WIN_DY(wv))) * ex + x0); win_in[wv] = true; }
    } else {
        const int tx = x0 + int(WIN_LX);
        const uint mx = 8u * uint(mirror(tx, ex));
        const bool ix = tx >= 0 && tx < ex;
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            const int ty = y0 + int(WIN_LY + WIN_DY(wv));
            win_at[wv] = uint(mirror(ty, ey) * ex) * 8u + mx; win_in[wv] = ix && ty >= 0 && ty < ey;
        }
    }
}
