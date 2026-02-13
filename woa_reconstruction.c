#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define PI 3.14159265358979323846
#define NPIX 512
#define NDET 512
#define NSLICE 512
#define NPA 473
#define MAX_ITER 5
#define NUM_WHALES 2

typedef struct {
    float *X;         // Flattened 3D image (NPIX^3 elements)
    float fitness;    // ||AX - B||^2
} Whale;

void weightgen(int i, int span, int Npa, float shift, int npix, int Ndet, int Nslice, float d, float scob, float scd, int *wtno, int *wt) {
    double y1, y2, x1, x2, z1, z2;
    double dia = 80.86, pixlen = dia / npix;
    double theta = (span * PI) / (Npa * 180);
    int total = 0;

    x1 = scob * sin(theta * i);
    y1 = -scob * cos(theta * i);
    z1 = 51.63 - i * shift / Npa;

    for (int j = 0; j < Nslice; j++) {
        for (int k = 0; k < Ndet; k++) {
            int t = 0;
            double p1 = ((Ndet / 2) - (0.5 + k)) * d;
            double p3 = z1 + ((Nslice / 2) - (j + 0.5)) * d;
            double p2 = scd - scob;
            x2 = p1 * cos(theta * i) - p2 * sin(theta * i);
            y2 = p1 * sin(theta * i) + p2 * cos(theta * i);
            z2 = p3;
            for (int l = 0; l < npix; l++) {
                double y21 = (-dia / 2) + l * pixlen;
                double x21 = x1 + (x2 - x1) * (y21 - y1) / (y2 - y1);
                double z21 = z2 * (y21 - y1) / (y2 - y1);
                if (y21 >= (-dia / 2) && y21 < (dia / 2) && x21 > (-dia / 2) && x21 <= (dia / 2) && z21 > (-dia / 2) && z21 <= (dia / 2)) {
                    int m1 = floor(((dia / 2) - x21) / pixlen);
                    int m2 = floor((y21 + (dia / 2)) / pixlen);
                    int m3 = floor(((dia / 2) - z21) / pixlen);
                    wt[total + t] = m1 * npix * npix + m3 * npix + m2;
                    t++;
                }
            }
            wtno[j * Ndet + k] = t;
            total += t;
        }
    }
}

void calprojdata(int Ndet, int Nslice, float *fini, float *phi, int *wtno, int *wt) {
    int total1 = 0;
    for (int j = 0; j < Ndet * Nslice; j++) {
        float phibar = 0;
        for (int k = 0; k < wtno[j]; k++) {
            int m = wt[total1 + k];
            phibar += fini[m];
        }
        total1 += wtno[j];
        phi[j] = phibar;
    }
}

float* read_B_from_file(const char *filename) {
    FILE *file = fopen(filename, "r");
    if (!file) {
        fprintf(stderr, "Error opening file %s\n", filename);
        exit(1);
    }

    float *B = (float *)malloc(NPA * NDET * NSLICE * sizeof(float));
    for (int i = 0; i < NPA * NDET * NSLICE; i++) {
        if (fscanf(file, "%f", &B[i]) != 1) {
            fprintf(stderr, "Error reading file %s\n", filename);
            exit(1);
        }
    }
    fclose(file);
    return B;
}

Whale* initialize_whales(int n_whales) {
    Whale *swarm = (Whale *)malloc(n_whales * sizeof(Whale));
    for (int i = 0; i < n_whales; i++) {
        swarm[i].X = (float *)malloc(NPIX * NPIX * NPIX * sizeof(float));
        for (int j = 0; j < NPIX * NPIX * NPIX; j++) {
            swarm[i].X[j] = (float)rand() / RAND_MAX;
        }
        swarm[i].fitness = INFINITY;
    }
    return swarm;
}

void evaluate_fitness(Whale *whale, float *B) {
    float residual = 0.0;
    int max_wt_size = (int)(1.8 * NPIX * NDET * NSLICE);

    #pragma omp parallel for reduction(+:residual)
    for (int i = 0; i < NPA; i++) {
        int *local_wtno = (int *)malloc(NDET * NSLICE * sizeof(int));
        int *local_wt = (int *)malloc(max_wt_size * sizeof(int));
        float *phi = (float *)malloc(NDET * NSLICE * sizeof(float));

        weightgen(i, 640, NPA, 0.136, NPIX, NDET, NSLICE, 0.8, 166.641, 1238.157, local_wtno, local_wt);
        calprojdata(NDET, NSLICE, whale->X, phi, local_wtno, local_wt);

        for (int j = 0; j < NDET * NSLICE; j++) {
            float diff = phi[j] - B[i * NDET * NSLICE + j];
            residual += diff * diff;
        }

        free(local_wtno);
        free(local_wt);
        free(phi);
    }

    whale->fitness = residual;
}

void log_fitness(Whale *whale, int whale_id, int iteration) {
    FILE *file = fopen("fitness_log.txt", "a");
    if (!file) return;
    fprintf(file, "Iteration: %d, Whale: %d, Fitness: %f\n", iteration, whale_id, whale->fitness);
    fclose(file);
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        printf("Usage: %s <B_file>\n", argv[0]);
        return 1;
    }

    srand(time(NULL));
    float *B = read_B_from_file(argv[1]);

    Whale *swarm = initialize_whales(NUM_WHALES);
    Whale best_whale;
    best_whale.X = (float *)malloc(NPIX * NPIX * NPIX * sizeof(float));
    best_whale.fitness = INFINITY;

    for (int iter = 0; iter < MAX_ITER; iter++) {
        printf("Iteration %d\n", iter + 1);

        #pragma omp parallel for
        for (int i = 0; i < NUM_WHALES; i++) {
            evaluate_fitness(&swarm[i], B);
            log_fitness(&swarm[i], i + 1, iter + 1);
        }

        int best_idx = 0;
        for (int i = 1; i < NUM_WHALES; i++) {
            if (swarm[i].fitness < swarm[best_idx].fitness) {
                best_idx = i;
            }
        }
        if (swarm[best_idx].fitness < best_whale.fitness) {
            best_whale.fitness = swarm[best_idx].fitness;
            #pragma omp parallel for
            for (int j = 0; j < NPIX * NPIX * NPIX; j++) {
                best_whale.X[j] = swarm[best_idx].X[j];
            }
        }

        float a = 2.0 - (iter * (2.0 / MAX_ITER));

        for (int i = 0; i < NUM_WHALES; i++) {
            Whale *current = &swarm[i];
            #pragma omp parallel for
            for (int j = 0; j < NPIX * NPIX * NPIX; j++) {
                float p = (float)rand() / RAND_MAX;
                float l = ((float)rand() / RAND_MAX) * 2.0 - 1.0;

                if (p < 0.5) {
                    float r1 = (float)rand() / RAND_MAX;
                    float r2 = (float)rand() / RAND_MAX;
                    float A = 2.0 * a * r1 - a;
                    float C = 2.0 * r2;

                    if (fabs(A) < 1.0) {
                        float D = fabs(C * best_whale.X[j] - current->X[j]);
                        current->X[j] = best_whale.X[j] - A * D;
                    } else {
                        int rand_idx = rand() % NUM_WHALES;
                        float X_rand = swarm[rand_idx].X[j];
                        float D = fabs(C * X_rand - current->X[j]);
                        current->X[j] = X_rand - A * D;
                    }
                } else {
                    float D_prime = fabs(best_whale.X[j] - current->X[j]);
                    current->X[j] = D_prime * exp(1.0 * l) * cos(2 * PI * l) + best_whale.X[j];
                }

                if (current->X[j] < 0.0) current->X[j] = 0.0;
            }
        }

        FILE *f = fopen("best_solution.dat", "wb");
        fwrite(best_whale.X, sizeof(float), NPIX * NPIX * NPIX, f);
        fclose(f);
    }

    free(B);
    for (int i = 0; i < NUM_WHALES; i++) {
        free(swarm[i].X);
    }
    free(swarm);
    free(best_whale.X);

    return 0;
}