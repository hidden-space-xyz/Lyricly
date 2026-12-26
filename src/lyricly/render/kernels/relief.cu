struct Slope {
    float h, x, z;
};

static __device__ __forceinline__ unsigned scramble(unsigned v) {
    v = v * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28) + 4)) ^ v) * 277803737u;
    return (v >> 22) ^ v;
}

static __device__ __forceinline__ float chance(int x, int z, int seed) { return scramble(x + scramble(z + scramble(seed))) / 4294967296.0f; }

static __device__ Slope waves(float x, float z, int seed) {
    int i = (int)floorf(x), j = (int)floorf(z);
    float fx = x - i, fz = z - j, corners[4][2];
    for (int k = 0; k < 4; k++) {
        float a = 6.2831853f * chance(i + (k & 1), j + (k >> 1), seed);
        corners[k][0] = cosf(a);
        corners[k][1] = sinf(a);
    }
    float ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10), uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
    float dux = 30 * fx * fx * (fx * (fx - 2) + 1), duz = 30 * fz * fz * (fz * (fz - 2) + 1);
    float a = corners[0][0] * fx + corners[0][1] * fz, b = corners[1][0] * (fx - 1) + corners[1][1] * fz;
    float c = corners[2][0] * fx + corners[2][1] * (fz - 1), d = corners[3][0] * (fx - 1) + corners[3][1] * (fz - 1), twist = a - b - c + d;
    return {
        1.5f * (a + ux * (b - a) + uz * (c - a) + ux * uz * twist),
        1.5f * (corners[0][0] + ux * (corners[1][0] - corners[0][0]) + uz * (corners[2][0] - corners[0][0]) + ux * uz * (corners[0][0] - corners[1][0] - corners[2][0] + corners[3][0]) + dux * (b - a + uz * twist)),
        1.5f * (corners[0][1] + ux * (corners[1][1] - corners[0][1]) + uz * (corners[2][1] - corners[0][1]) + ux * uz * (corners[0][1] - corners[1][1] - corners[2][1] + corners[3][1]) + duz * (c - a + ux * twist)),
    };
}

static __device__ float layered(float x, float z, int seed, int octaves) {
    float total = 0, amplitude = 0.55f;
    for (int k = 0; k < octaves; k++) {
        total += amplitude * waves(x, z, seed + k).h;
        x *= 2.03f;
        z *= 2.03f;
        amplitude *= 0.5f;
    }
    return total;
}
