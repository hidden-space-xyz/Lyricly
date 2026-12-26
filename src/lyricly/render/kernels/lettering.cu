static __device__ __forceinline__ void cubic(float u, float* w) {
    float v = 1 - u;
    w[0] = -0.5f * u * v * v;
    w[1] = 1 + u * u * (1.5f * u - 2.5f);
    w[2] = 1 + v * v * (1.5f * v - 2.5f);
    w[3] = -0.5f * v * u * u;
}

static __device__ void sample_words(Image words, int rows, int columns, float x, float y, float* total) {
    x -= 0.5f;
    y -= 0.5f;
    for (int c = 0; c < 4; c++) total[c] = 0;
    if (!(x > -2 && y > -2 && x < columns + 1 && y < rows + 1)) return;
    int i = (int)floorf(x), j = (int)floorf(y);
    float across[4], down[4];
    cubic(x - i, across);
    cubic(y - j, down);
    for (int q = 0; q < 4; q++) {
        int line = j + q - 1;
        if (line < 0 || line >= rows) continue;
        for (int p = 0; p < 4; p++) {
            int place = i + p - 1;
            if (place < 0 || place >= columns) continue;
            for (int c = 0; c < 4; c++) total[c] += across[p] * down[q] * words[(c * rows + line) * columns + place];
        }
    }
    for (int c = 0; c < 4; c++) total[c] = fmaxf(total[c], 0.0f);
    total[3] = fminf(total[3], 1.0f);
}
