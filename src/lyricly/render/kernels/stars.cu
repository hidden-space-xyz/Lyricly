extern "C" __global__ void stars(float* canvas, Image catalogue, int count, int rows, int columns, double time, double angle_cosine, double angle_sine) {
    POINT(count)
    Image q = catalogue + 11 * index;
    float t = time, cosine = angle_cosine, sine = angle_sine, ahead = q[2] * cosine + q[1] * sine;
    if (ahead <= 0.12f || q[1] <= -0.02f) return;
    float low = clamp(1.25f - q[1] * 1.6f, 0.45f, 1.2f);
    float beat = 1 + low * (0.38f * sinf(t * (3 + 5 * q[7]) + q[8] * 6.28f) + 0.24f * sinf(t * (9 + 7 * q[9]) + q[10] * 6.28f));
    float power = q[3] * fmaxf(beat, 0.05f), weight[3] = {power * q[4], power * q[5], power * q[6]};
    splat(canvas, rows, columns, q[0] / ahead * FOCAL + CX, HORIZON - (q[1] * cosine - q[2] * sine) / ahead * FOCAL, weight, 3);
}
