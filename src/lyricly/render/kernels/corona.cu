static __device__ Color warm(Color cold, Color mauve, Color hot, Color furious, float heat, float fury) {
    Color c = heat < 0.40f ? mix(cold, mauve, smoothstep(0.0f, 0.40f, heat)) : mix(mauve, hot, smoothstep(0.40f, 0.78f, heat));
    return mix(c, furious, fury);
}

static __device__ float prominences(Image noise, Image arches, int count, float t, float rho, float angle, float fire, float hit, float flow) {
    if (rho <= 0.998f || rho >= 1.6f) return 0;
    float rough = sample_noise(noise, angle * 5 + 0.012f * t, rho * 3.2f - flow * 0.10f), total = 0, peak = 0;
    for (int k = 0; k < count; k++) {
        Image q = arches + 6 * k;
        if (q[5] > 0.42f + 0.58f * fire) continue;
        float life = 0.5f + 0.5f * sinf(t * q[4] + q[3]);
        float height = q[2] * (0.30f + 0.70f * life) * (0.55f + 1.15f * fire) * (1 + 0.10f * hit), half_width = q[1] * (0.8f + 0.5f * fire);
        peak = fmaxf(peak, height);
        if (fabsf(angle - q[0]) >= 1.5f * half_width + 0.015f) continue;
        float u = (angle - q[0] - 0.0035f * rough) / half_width, w = fmaxf((rho - 1) / height + 0.10f * rough, 0.0f);
        float f = sqrtf(u * u + w * w);
        float strands = expf(-square((f - 1.0f) / 0.045f)) + 0.7f * expf(-square((f - 0.84f) / 0.035f));
        strands += 0.5f * expf(-square((f - 0.69f) / 0.05f)) + 0.4f * expf(-square((f - 1.13f) / 0.03f));
        total += strands * expf(-0.5f * w * w) * (0.35f + 0.65f * life);
    }
    if (total == 0 || rho >= 1 + 1.9f * peak) return 0;
    float fine = sample_noise(noise, angle * 21, rho * 9 - flow * 0.35f);
    return total * fmaxf(0.55f + 0.45f * tanhf(1.6f * fine), 0.0f);
}

extern "C" __global__ void corona(
    float* output, float* moon, float* rho_output, Image xs, Image hs, Image n1, Image n2, Image n3, Image petals, int petal_count, Image arches, int arch_count,
    int rows, int columns, double time, double radius, double fire_level, double heat_level, double fury_level, double hit_level, double wind_level, double flow_level, double light_level
) {
    PIXEL(rows, columns)
    float t = time, fire = fire_level, heat = heat_level, fury = fury_level, hit = hit_level, wind = wind_level, flow = flow_level, light = light_level;
    float x = xs[index], h = hs[row], f1 = fminf(fire, 1.0f);
    float rho = sqrtf(x * x + h * h) / (float)radius / (1 + 0.010f * hit), angle = atan2f(h, x) / 3.14159265358979f;
    float e = fmaxf(rho - 1, 0.0f), limb = smoothstep(0.9985f, 1.0012f, rho), body = 0;
    if (limb > 0) {
        float bend = sample_noise(n1, angle * 0.55f + 0.004f * t, 0.23f + 0.0011f * t);
        float a = angle + bend * 0.055f * e + wind * 0.035f * powf(e, 1.3f) * f1, le = logf(1 + 5 * e);
        float strand = 0.50f * sample_noise(n3, a * 1.35f + 0.1f, le * 0.055f - flow * 0.020f);
        strand += 0.36f * sample_noise(n3, a * 3.7f + 0.4f, le * 0.085f - flow * 0.034f + 0.2f);
        strand += 0.26f * sample_noise(n3, a * 8.9f + 0.7f, le * 0.120f - flow * 0.050f + 0.5f);
        float sharp = 0.30f + 0.70f * expf(-e / mix(0.17f, 0.45f, f1));
        float fiber = fmaxf(1 + (0.62f + 0.16f * f1) * strand * sharp, 0.04f);
        float petal = 0, spread = 1 / (0.42f + 0.72f / (1 + 3.4f * e));
        for (int k = 0; k < petal_count; k++) {
            Image q = petals + 5 * k;
            float z = (a - q[0]) * spread / q[1], depth = z * z + e / (q[2] * (1 + 0.40f * f1 + 0.25f * hit));
            if (depth < 30) petal += expf(-depth) * q[3] * (1 + 0.22f * sinf(t * 0.13f + q[4]));
        }
        float inner = 1.75f * expf(-e / 0.017f) + 0.46f * expf(-e / 0.060f), outer = 0.066f * expf(-e / 0.24f) + 0.0045f * expf(-e / 0.62f);
        body = inner * (0.55f + 0.45f * fiber) + (0.40f * petal * (0.75f + 0.35f * f1) + outer * 1.5f) * fiber;
        if (fire > 0.02f) {
            float q1 = sample_noise(n2, a * 2.3f, e * 0.75f - flow * 0.11f), q2 = sample_noise(n1, a * 3.1f + 0.5f, e * 0.9f - flow * 0.15f);
            float tongue = sample_noise(n1, a * 1.15f + 0.013f * t, 0.61f + 0.019f * t);
            float plasma = 0.60f * sample_noise(n3, a * 2.6f + q1 * 0.045f, e * 0.62f - flow * 0.115f + q2 * 0.040f);
            plasma += 0.44f * sample_noise(n3, a * 6.4f + q1 * 0.070f, e * 1.25f - flow * 0.205f + q2 * 0.050f);
            plasma += 0.30f * sample_noise(n3, a * 15.0f + q2 * 0.090f, e * 2.5f - flow * 0.36f);
            float reach = (0.040f + 0.120f * fire) * (0.72f + 0.36f * smoothstep(-1.0f, 1.7f, tongue)) * (1 + 0.30f * hit);
            body += expf(-powf(e / reach, 1.25f)) * expf(0.80f * fminf(plasma, 1.5f) - 0.20f) * 1.05f * f1;
        }
        body *= limb;
    }
    Color bright = warm(rgb(0.80f, 0.93f, 1.06f), rgb(1.05f, 0.80f, 0.98f), rgb(1.35f, 0.80f, 0.36f), rgb(1.45f, 0.62f, 0.22f), heat, fury);
    Color deep = warm(rgb(0.50f, 0.78f, 1.10f), rgb(0.98f, 0.46f, 0.92f), rgb(1.25f, 0.24f, 0.035f), rgb(1.20f, 0.085f, 0.020f), heat, fury);
    Color image = mix(deep, bright, powf(body / (body + 0.55f), 1.35f)) * body;
    float rim = expf(-square((rho - 1.0022f) / 0.0016f));
    if (rim > 0) image = image + rgb(1.5f, 0.26f, 0.24f) * (rim * (0.55f + 0.45f * tanhf(1.8f * sample_noise(n1, angle * 1.7f, 0.4f + 0.004f * t))) * (0.75f + 1.6f * f1));
    Color flame = mix(rgb(1.6f, 0.30f, 0.30f), rgb(2.2f, 0.62f, 0.12f), smoothstep(0.4f, 0.8f, heat));
    image = image + flame * (prominences(n3, arches, arch_count, t, rho, angle, fminf(fire, 1.3f), hit, flow) * (0.45f + f1));
    store(output, size, index, image * light);
    moon[index] = smoothstep(1.0006f, 0.9985f, rho);
    rho_output[index] = rho;
}
