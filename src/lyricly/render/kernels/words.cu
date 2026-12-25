extern "C" __global__ void letter(
    float* output, Image ink, int ink_rows, int ink_columns, int rows, int columns, int first_row, int first_column,
    double center_x, double center_y, double cosine, double sine, double skew, double scale_x, double scale_y, double middle, double axis, double write_tip
) {
    PIXEL(rows, columns)
    float ex = (column + first_column + 0.5f) / DENSITY - (float)center_x, ey = (row + first_row + 0.5f) / DENSITY - (float)center_y;
    float x = ex * (float)cosine + ey * (float)sine, y = ey * (float)cosine - ex * (float)sine, tip = write_tip;
    x = (x + (float)skew * y) / (float)scale_x + (float)middle;
    y = y / (float)scale_y + (float)axis;
    output[index] = sample_ink(ink, ink_rows, ink_columns, x * DENSITY, y * DENSITY) * smoothstep(tip + 10, tip - 26, x - 0.22f * (y - (float)axis));
}

extern "C" __global__ void paint(
    float* layers, Image opacity, Image color, int textured, int rows, int columns, int first_row, int first_column, int frame_rows, int frame_columns, double alpha, double mirror_alpha
) {
    PIXEL(rows, columns)
    float a = saturate(opacity[index] * smoothstep(WATERLINE - 2.0f, WATERLINE - 14.0f, (row + first_row) / DENSITY));
    if (a == 0) return;
    Color c = textured ? pixel(color, size, index) : load(color);
    int frame_size = frame_rows * frame_columns, place = (row + first_row) * frame_columns + column + first_column;
    for (int k = 0; k < 2; k++) {
        float* layer = layers + 4 * k * frame_size;
        float b = a * (float)(k ? mirror_alpha : alpha);
        store(layer, frame_size, place, pixel(layer, frame_size, place) * (1 - b) + c * b);
        layer[3 * frame_size + place] = 1 - (1 - layer[3 * frame_size + place]) * (1 - b);
    }
}

extern "C" __global__ void dust(float* canvas, Image points, int count, int rows, int columns) {
    POINT(count)
    splat(canvas, rows, columns, points[index], points[count + index], points + 2 * count + index, 1);
}
