extern "C" __global__ void blur(float* output, Image input, Image weights, int radius, int vertical, int channels, int rows, int columns) {
    PIXEL(rows, columns)
    int position = vertical ? row : column, last = (vertical ? rows : columns) - 1, step = vertical ? columns : 1;
    for (int c = 0; c < channels; c++) {
        Image line = input + c * size + index - position * step;
        float total = 0;
        for (int k = -radius; k <= radius; k++) total += line[min(max(position + k, 0), last) * step] * weights[k + radius];
        output[c * size + index] = total;
    }
}
