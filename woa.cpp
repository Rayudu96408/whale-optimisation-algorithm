#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <ctime>

using namespace std;

const int NUM_WHALES = 30;
const int MAX_ITER = 100;
const double a_max = 2.0;
const double b_const = 1.5; // Logarithmic spiral coefficient

vector<vector<double>> b_matrix;

void readBMatrix(const string &filename)
{
    ifstream file(filename);
    if (!file)
    {
        cerr << "Error opening file!" << endl;
        exit(1);
    }
    double value;
    vector<double> row;
    while (file >> value)
    {
        row.push_back(value);
        if (file.peek() == '\n')
        {
            b_matrix.push_back(row);
            row.clear();
        }
    }
    file.close();
}

double fitnessFunction(const vector<double> &b_)
{
    double sum = 0.0;
    for (double val : b_)
    {
        sum += val * val;
    }
    return sum;
}

vector<double> getRandomSolution(int dim)
{
    vector<double> solution(dim);
    for (double &val : solution)
    {
        val = ((double)rand() / RAND_MAX) * 10 - 5;
    }
    return solution;
}

void WOA(int dim)
{
    vector<vector<double>> whales(NUM_WHALES, vector<double>(dim));
    vector<double> best_solution = getRandomSolution(dim);
    double best_fitness = fitnessFunction(best_solution);

    for (int i = 0; i < NUM_WHALES; i++)
    {
        whales[i] = getRandomSolution(dim);
    }

    for (int iter = 0; iter < MAX_ITER; iter++)
    {
        for (int i = 0; i < NUM_WHALES; i++)
        {
            double a = 2.0 - iter * (2.0 / MAX_ITER);
            double A = 2.0 * a * ((double)rand() / RAND_MAX) - a;
            double C = 2.0 * ((double)rand() / RAND_MAX);
            double l = (double)rand() / RAND_MAX;

            vector<double> new_solution(dim);
            if (fabs(A) < 1)
            {
                for (int j = 0; j < dim; j++)
                {
                    new_solution[j] = best_solution[j] - A * fabs(C * best_solution[j] - whales[i][j]);
                }
            }
            else
            {
                for (int j = 0; j < dim; j++)
                {
                    new_solution[j] = best_solution[j] + b_const * pow(l, 2) * cos(2 * M_PI * l);
                }
            }
            double new_fitness = fitnessFunction(new_solution);
            if (new_fitness < best_fitness)
            {
                best_solution = new_solution;
                best_fitness = new_fitness;
            }
        }
    }
    cout << "Optimized b_: ";
    for (double val : best_solution)
    {
        cout << val << " ";
    }
    cout << "\nBest Fitness: " << best_fitness << endl;
}

int main()
{
    srand(time(0));
    string filename = "b_matrix.txt";
    readBMatrix(filename);
    int dim = b_matrix.size();
    WOA(dim);
    return 0;
}