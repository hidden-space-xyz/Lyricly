extern "C" __global__ void dust(float* canvas, Image points, int count, int rows, int columns) {
    POINT(count)
    splat(canvas, rows, columns, points[index], points[count + index], points + 2 * count + index, 1);
}
