#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

// NPIX, NDET, NSLICE → Dimensions of the 3D image.
// NPA → Number of projection angles.
// NUM_WHALES → Number of candidate solutions (whales).
// MAX_ITER → Maximum iterations for optimization

#define PI 3.14159265358979323846
#define NPIX 512
#define NDET 512
#define NSLICE 512
#define NPA 473
#define MAX_ITER 10
#define NUM_WHALES 2

// Structure to represent a whale (candidate solution)
typedef struct
{
    float *X;      // Flattened 3D image (NPIX^3 elements)
    float fitness; // Fitness value (||AX - B||^2)
} Whale;

// Instead of storing a full dense matrix A, it only stores relevant weights (nonzero elements), making computation efficient.
// Function to generate the sparse weight matrix A for a given projection angle
void weightgen(int i, int span, int Npa, float shift, int npix, int Ndet, int Nslice, float d, float scob, float scd, int *wtno, int *wt)
{
    double y1, y2, x1, x2, z1, z2;
    double dia = 80.86, pixlen = dia / npix;
    double theta = (span * PI) / (Npa * 180);
    int total = 0;

    // Calculate source position (x1, y1, z1)
    x1 = scob * sin(theta * i);
    y1 = -scob * cos(theta * i);
    z1 = 51.63 - i * shift / Npa;

    // Loop over detector pixels
    for (int j = 0; j < Nslice; j++)
    {
        for (int k = 0; k < Ndet; k++)
        {
            int t = 0;
            // Calculate detector pixel position (x2, y2, z2)
            double p1 = ((Ndet / 2) - (0.5 + k)) * d;
            double p3 = z1 + ((Nslice / 2) - (j + 0.5)) * d;
            double p2 = scd - scob;
            x2 = p1 * cos(theta * i) - p2 * sin(theta * i);
            y2 = p1 * sin(theta * i) + p2 * cos(theta * i);
            z2 = p3;

            // Loop over image pixels to find intersections
            for (int l = 0; l < npix; l++)
            {
                double y21 = (-dia / 2) + l * pixlen;
                double x21 = x1 + (x2 - x1) * (y21 - y1) / (y2 - y1);
                double z21 = z2 * (y21 - y1) / (y2 - y1);

                // Check if the intersection is within the image bounds
                if (y21 >= (-dia / 2) && y21 < (dia / 2) && x21 > (-dia / 2) && x21 <= (dia / 2) && z21 > (-dia / 2) && z21 <= (dia / 2))
                {
                    // Calculate the voxel index
                    int m1 = floor(((dia / 2) - x21) / pixlen);
                    int m2 = floor((y21 + (dia / 2)) / pixlen);
                    int m3 = floor(((dia / 2) - z21) / pixlen);
                    wt[total + t] = m1 * npix * npix + m3 * npix + m2;
                    t++;
                }
            }
            // Store the number of non-zero entries for this detector pixel
            wtno[j * Ndet + k] = t;
            total += t;
        }
    }
}

// This is required to compare with the target projection data B and compute the error.
// Function to compute the projection data AX using the sparse weight matrix
void calprojdata(int Ndet, int Nslice, float *fini, float *phi, int *wtno, int *wt)
{
    int total1 = 0;
    // Loop over detector pixels
    for (int j = 0; j < Ndet * Nslice; j++)
    {
        float phibar = 0;
        // Loop over non-zero entries in the weight matrix
        for (int k = 0; k < wtno[j]; k++)
        {
            int m = wt[total1 + k];
            phibar += fini[m]; // Accumulate the contribution of each voxel
        }
        total1 += wtno[j];
        phi[j] = phibar; // Store the computed projection value
    }
}

// Function to read the target projection data B from a file
// reading from B_bar.txt (generated through mergecode.c)
float *read_B_from_file(const char *filename)
{
    FILE *file = fopen(filename, "r");
    if (!file)
    {
        fprintf(stderr, "Error opening file %s\n", filename);
        exit(1);
    }

    // Allocate memory for B
    float *B = (float *)malloc(NPA * NDET * NSLICE * sizeof(float));
    for (int i = 0; i < NPA * NDET * NSLICE; i++)
    {
        if (fscanf(file, "%f", &B[i]) != 1)
        {
            fprintf(stderr, "Error reading file %s\n", filename);
            exit(1);
        }
    }
    fclose(file);
    return B;
}

// Function to initialize the population of whales (candidate solutions)
// Each whale’s 3D image X is randomly initialized.
Whale *initialize_whales(int n_whales)
{
    Whale *swarm = (Whale *)malloc(n_whales * sizeof(Whale));
    for (int i = 0; i < n_whales; i++)
    {
        swarm[i].X = (float *)malloc(NPIX * NPIX * NPIX * sizeof(float));
        // Initialize each whale with random values
        for (int j = 0; j < NPIX * NPIX * NPIX; j++)
        {
            swarm[i].X[j] = (float)rand() / RAND_MAX;
        }
        swarm[i].fitness = INFINITY; // Initialize fitness to a large value
    }
    return swarm;
}

// Function to evaluate the fitness of a whale (||AX - B||^2)
// Computes ||AX - B||², the Mean Squared Error (MSE).
void evaluate_fitness(Whale *whale, float *B)
{
    float residual = 0.0;
    int max_wt_size = (int)(1.8 * NPIX * NDET * NSLICE);

// Loop over projection angles
// Uses OpenMP to parallelize across projection angles.
#pragma omp parallel for reduction(+ : residual)
    for (int i = 0; i < NPA; i++)
    {
        int *local_wtno = (int *)malloc(NDET * NSLICE * sizeof(int));
        int *local_wt = (int *)malloc(max_wt_size * sizeof(int));
        float *phi = (float *)malloc(NDET * NSLICE * sizeof(float));

        // Generate the sparse weight matrix for this projection angle
        weightgen(i, 640, NPA, 0.136, NPIX, NDET, NSLICE, 0.8, 166.641, 1238.157, local_wtno, local_wt);
        // Compute the projection data AX
        calprojdata(NDET, NSLICE, whale->X, phi, local_wtno, local_wt);

        // Compute the residual (||AX - B||^2)
        for (int j = 0; j < NDET * NSLICE; j++)
        {
            float diff = phi[j] - B[i * NDET * NSLICE + j];
            residual += diff * diff;
        }

        // Free temporary memory
        free(local_wtno);
        free(local_wt);
        free(phi);
    }

    // Update the whale's fitness
    whale->fitness = residual;
}

// Function to log the fitness of a whale into fitness_log.txt
// Tracks improvement over iterations.

void log_fitness(Whale *whale, int whale_id, int iteration)
{
    FILE *file = fopen("fitness_log.txt", "a");
    if (!file)
        return;
    // Write fitness data to the log file
    fprintf(file, "Iteration: %d, Whale: %d, Fitness: %f\n", iteration, whale_id, whale->fitness);
    fclose(file);
}
// Lower fitness = better reconstruction, as it minimizes the error

// Main function
int main(int argc, char *argv[])
{
    if (argc < 2)
    {
        printf("Usage: %s <B_file>\n", argv[0]);
        return 1;
    }

    srand(time(NULL));
    printf("Reading B matrix from file...\n");
    float *B = read_B_from_file(argv[1]);

    printf("Initializing whale population...\n");
    Whale *swarm = initialize_whales(NUM_WHALES);
    Whale best_whale;
    best_whale.X = (float *)malloc(NPIX * NPIX * NPIX * sizeof(float));
    best_whale.fitness = INFINITY;

    // Main optimization loop
    for (int iter = 0; iter < MAX_ITER; iter++)
    {
        printf("\nIteration %d\n", iter + 1);

// Evaluate fitness of each whale (PARALLEL)
#pragma omp parallel for
        for (int i = 0; i < NUM_WHALES; i++)
        {
            printf("Evaluating fitness of whale %d...\n", i + 1);
            evaluate_fitness(&swarm[i], B);
            log_fitness(&swarm[i], i + 1, iter + 1);
        }

        // Find the best whale in the current iteration
        int best_idx = 0;
        for (int i = 1; i < NUM_WHALES; i++)
        {
            if (swarm[i].fitness < swarm[best_idx].fitness)
            {
                best_idx = i;
            }
        }
        // Update the global best solution
        if (swarm[best_idx].fitness < best_whale.fitness)
        {
            printf("New best fitness: %f\n", swarm[best_idx].fitness);
            best_whale.fitness = swarm[best_idx].fitness;
            // Updating the whale positions
#pragma omp parallel for
            for (int j = 0; j < NPIX * NPIX * NPIX; j++)
            {
                best_whale.X[j] = swarm[best_idx].X[j];
            }
        }

        // Update whale positions using WOA
        float a = 2.0 - (iter * (2.0 / MAX_ITER));
        printf("Updating whale positions with a = %f...\n", a);

        for (int i = 0; i < NUM_WHALES; i++)
        {
            Whale *current = &swarm[i];
#pragma omp parallel for
            for (int j = 0; j < NPIX * NPIX * NPIX; j++)
            {
                float p = (float)rand() / RAND_MAX;
                float l = ((float)rand() / RAND_MAX) * 2.0 - 1.0;

                if (p < 0.5)
                {
                    float r1 = (float)rand() / RAND_MAX;
                    float r2 = (float)rand() / RAND_MAX;
                    float A = 2.0 * a * r1 - a;
                    float C = 2.0 * r2;

                    if (fabs(A) < 1.0)
                    {
                        // Encircling prey Update positions
                        float D = fabs(C * best_whale.X[j] - current->X[j]);
                        current->X[j] = best_whale.X[j] - A * D;
                    }
                    else
                    {
                        // Search for prey Update positions
                        int rand_idx = rand() % NUM_WHALES;
                        float X_rand = swarm[rand_idx].X[j];
                        float D = fabs(C * X_rand - current->X[j]);
                        current->X[j] = X_rand - A * D;
                    }
                }
                else
                {
                    // Update positions using Bubble-net attacking
                    float D_prime = fabs(best_whale.X[j] - current->X[j]);
                    current->X[j] = D_prime * exp(1.0 * l) * cos(2 * PI * l) + best_whale.X[j];
                }

                // Ensure non-negativity
                if (current->X[j] < 0.0)
                    current->X[j] = 0.0;
            }
        }

        // Save the best solution to a file
        FILE *f = fopen("best_solution.dat", "wb");
        fwrite(best_whale.X, sizeof(float), NPIX * NPIX * NPIX, f);
        fclose(f);
    }

    printf("Optimization complete. Best solution saved to 'best_solution.dat'.\n");

    // Free memory
    free(B);
    for (int i = 0; i < NUM_WHALES; i++)
    {
        free(swarm[i].X);
    }
    free(swarm);
    free(best_whale.X);

    return 0;
}