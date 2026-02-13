#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define PI 3.1428571

void weightgen(int i, int span, int Npa, float shift, int npix, int Ndet, int Nslice, float d, float scob, float scd, int *wtno, int *wt)
{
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

void calprojdata(int Ndet, int Nslice, float *fini, float *phi, int *wtno, int *wt)
{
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


int main(int argc, char *argv[])
{
    if (argc < 2) {
        printf("Usage: %s <input_file>\n", argv[0]);
        return 1;
    }
    
    clock_t start = clock();

    int npix = 512, Npa = 473, Ndet = 512, Nslice = 512, span = 640;
    float d = 0.8, scob = 166.641, scd = 1238.157, shift = 0.136;
    int Nvox = npix * npix * npix;
    int max_wt_size = (int)(1.8 * npix * Ndet * Nslice);

    float *fini = (float *)malloc(Nvox * sizeof(float));
    if (!fini) {
        printf("Memory allocation failed!\n");
        return 1;
    }
    
    printf("opening image file\n");

    FILE *fid = fopen(argv[1], "r");
    if (!fid) {
        printf("Error opening image file %s\n", argv[1]);
        return 1;
    }
    
    printf("reading image file\n");

    for (int i = 0; i < npix; i++) {
        for (int j = 0; j < npix; j++) {
            for (int k = 0; k < npix; k++) {
                if (fscanf(fid, "%f", &fini[i * npix * npix + j * npix + k]) != 1) {
                    printf("Error reading image file!\n");
                    return 1;
                }
            }
        }
    }
    fclose(fid);
    
    printf("starting computation\n");
    
    #pragma omp parallel for
    for (int i = 0; i < Npa; i++) {
        char temp_filename[50];
        sprintf(temp_filename, "temp_phi_%d.txt", i);
        FILE *temp_file = fopen(temp_filename, "w");
        if (!temp_file) {
            printf("Error opening temporary file %s\n", temp_filename);
            continue;
        }
        
        int *wtno = (int *)malloc(Ndet * Nslice * sizeof(int));
        int *wt = (int *)malloc(max_wt_size * sizeof(int));
        float *phi = (float *)malloc(Ndet * Nslice * sizeof(float));

        if (!wtno || !wt || !phi) {
            printf("Memory allocation failed in thread %d!\n", i);
            fclose(temp_file);
            continue;
        }

        weightgen(i, span, Npa, shift, npix, Ndet, Nslice, d, scob, scd, wtno, wt);
        calprojdata(Ndet, Nslice, fini, phi, wtno, wt);

        for (int j = 0; j < Ndet * Nslice; j++) {
            fprintf(temp_file, "%f\n", phi[j]);
        }

        fclose(temp_file);
        free(wt);
        free(wtno);
        free(phi);
    }
    
    printf("opening output file\n");
    
    FILE *bfile = fopen("B_bar.txt", "w");
    if (!bfile) {
        printf("Error opening final output file!\n");
        return 1;
    }
    
    printf("merging temp files\n");

    for (int i = 0; i < Npa; i++) {
        char temp_filename[50];
        sprintf(temp_filename, "temp_phi_%d.txt", i);
        FILE *temp_file = fopen(temp_filename, "r");
        if (!temp_file) continue;

        float val;
        while (fscanf(temp_file, "%f", &val) == 1) {
            fprintf(bfile, "%f\n", val);
        }

        fclose(temp_file);
        remove(temp_filename);
    }
    fclose(bfile);
    
    clock_t end = clock();
    double time_taken = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("Total execution time: %f seconds\n", time_taken);
    printf("Output B stored in 'B_bar.txt'.\n");
    
    free(fini);
    return 0;
}
