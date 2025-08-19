
#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <climits>
#include <algorithm>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

using namespace std;



#define MAX_CITIES 20000
#define MAX_EDGES 1000000
#define MAX_PATH_LEN 1000
#define INF 1000000000
#define MAX_DROPS_PER_THREAD 1000

__device__ int d_num_cities;
__device__ int d_max_dist_elderly;
__device__ int d_shelter_capacity[MAX_CITIES];
__device__ bool d_is_shelter[MAX_CITIES];

__device__ int d_row_ptr[MAX_CITIES + 1];
__device__ int d_col_idx[MAX_EDGES];
__device__ int d_weights[MAX_EDGES];

__global__ void assignPeopleKernel(
    int* pop_city, int* prime_count, int* elder_count, int num_populated,
    int* path_output, int* path_lengths, int* drop_output, int* drop_lengths, long long max_cycles
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_populated) return;


    long long start_clock = clock64();


    int src = pop_city[tid];
    int cur_prime = prime_count[tid];
    int cur_elder = elder_count[tid];
    int total_drops = 0, total_path_len = 0;
    int walk_dist = 0;
    bool visited_shelters[MAX_CITIES] = {0};
    path_output[tid * MAX_PATH_LEN + total_path_len++] = src;

    while (cur_prime > 0 || cur_elder > 0) {
        
        
        long long now = clock64();
        long long elapsed_cycles = now - start_clock;

        if (elapsed_cycles >= max_cycles) {


            drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 0] = src;
            drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 1] = cur_prime;
            drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 2] = cur_elder;
            total_drops++;
            
            path_lengths[tid] = total_path_len;
            drop_lengths[tid] = total_drops;
            return;
        }



        int dist[MAX_CITIES], visited[MAX_CITIES], parent[MAX_CITIES];
        for (int i = 0; i < MAX_CITIES; i++) {
            dist[i] = INF;
            visited[i] = 0;
            parent[i] = -1;
        }
        dist[src] = 0;

        for (int c = 0; c < d_num_cities; c++) {
            int u = -1;
            for (int i = 0; i < d_num_cities; i++) {
                if (!visited[i] && (u == -1 || dist[i] < dist[u])) u = i;
            }
            if (u == -1 || dist[u] == INF) break;
            visited[u] = 1;

            for (int e = d_row_ptr[u]; e < d_row_ptr[u + 1]; e++) {
                int v = d_col_idx[e];
                int w = d_weights[e];
                if (dist[v] > dist[u] + w) {
                    dist[v] = dist[u] + w;
                    parent[v] = u;
                }
            }
        }

        int best_shelter = -1, min_dist = INF;
        for (int i = 0; i < d_num_cities; i++) {
            if (d_is_shelter[i] && !visited_shelters[i] && dist[i] < min_dist && d_shelter_capacity[i] > 0) {
                min_dist = dist[i];
                best_shelter = i;
            }
        }

        if (best_shelter == -1) {
            drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 0] = src;
            drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 1] = cur_prime;
            drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 2] = cur_elder;
            drop_lengths[tid] = total_drops + 1;
            path_lengths[tid] = total_path_len;
            return;
        }

        visited_shelters[best_shelter] = true;

        int path[MAX_CITIES], path_len = 0;
        for (int v = best_shelter; v != -1; v = parent[v]) path[path_len++] = v;
        for (int i = 0; i < path_len / 2; i++) {
            int temp = path[i];
            path[i] = path[path_len - i - 1];
            path[path_len - i - 1] = temp;
        }
        for (int i = 1; i < path_len; i++)
            path_output[tid * MAX_PATH_LEN + total_path_len++] = path[i];

        bool drop_opt = (walk_dist + min_dist > d_max_dist_elderly);
        for (int i = 1; i < path_len && cur_elder > 0; i++) {
            int u = path[i - 1], v = path[i];
            int step_dist = INF;
            for (int e = d_row_ptr[u]; e < d_row_ptr[u + 1]; e++) {
                if (d_col_idx[e] == v) {
                    step_dist = d_weights[e];
                    break;
                }
            }
            walk_dist += step_dist;
            if ((walk_dist > d_max_dist_elderly) || (drop_opt && !d_is_shelter[u])) {
                drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 0] = u;
                drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 1] = 0;
                drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 2] = cur_elder;
                cur_elder = 0;
                total_drops++;
                break;
            }
        }

        int shelter = best_shelter;
        int dropped_elder = 0, dropped_prime = 0;
        int capacity_before = atomicSub(&d_shelter_capacity[shelter], cur_elder + cur_prime);
        int available = max(0, capacity_before);

        dropped_elder = min(cur_elder, available);
        available -= dropped_elder;
        dropped_prime = min(cur_prime, available);


        drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 0] = shelter;
        drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 1] = dropped_prime;
        drop_output[tid * MAX_DROPS_PER_THREAD * 3 + total_drops * 3 + 2] = dropped_elder;
        

        cur_elder -= dropped_elder;
        cur_prime -= dropped_prime;
        total_drops++;
        src = shelter;


        
        
    }

    path_lengths[tid] = total_path_len;
    drop_lengths[tid] = total_drops;
}


int main(int argc, char* argv[]) {

    
    if (argc != 3) {
        cerr << "Usage: ./code <input_file> <output_file>\n";
        return 1;
    }

    ifstream infile(argv[1]);
    ofstream outfile(argv[2]);

    int num_cities, num_roads;
    infile >> num_cities >> num_roads;

    vector<vector<pair<int, int>>> adj(num_cities);
    for (int i = 0; i < num_roads; i++) {
        int u, v, l, c;
        infile >> u >> v >> l >> c;
        adj[u].emplace_back(v, l);
        adj[v].emplace_back(u, l);
    }

    // Convert to CSR
    vector<int> h_row_ptr(num_cities + 1, 0), h_col_idx, h_weights;
    for (int i = 0; i < num_cities; i++) {
        h_row_ptr[i + 1] = h_row_ptr[i] + adj[i].size();
        for (auto& [v, w] : adj[i]) {
            h_col_idx.push_back(v);
            h_weights.push_back(w);
        }
    }

    int num_shelters;
    infile >> num_shelters;
    bool h_is_shelter[MAX_CITIES] = {false};
    int h_shelter_capacity[MAX_CITIES] = {0};
    for (int i = 0; i < num_shelters; i++) {
        int city, cap;
        infile >> city >> cap;
        h_is_shelter[city] = true;
        h_shelter_capacity[city] = cap;
    }

    int num_populated;
    infile >> num_populated;
    vector<int> h_pop_city(num_populated), h_prime(num_populated), h_elder(num_populated);
    for (int i = 0; i < num_populated; i++) {
        infile >> h_pop_city[i] >> h_prime[i] >> h_elder[i];
    }

    int max_dist_elderly;
    infile >> max_dist_elderly;

    cudaMemcpyToSymbol(d_num_cities, &num_cities, sizeof(int));
    cudaMemcpyToSymbol(d_max_dist_elderly, &max_dist_elderly, sizeof(int));
    cudaMemcpyToSymbol(d_is_shelter, h_is_shelter, sizeof(bool) * MAX_CITIES);
    cudaMemcpyToSymbol(d_shelter_capacity, h_shelter_capacity, sizeof(int) * MAX_CITIES);
    cudaMemcpyToSymbol(d_row_ptr, h_row_ptr.data(), sizeof(int) * (num_cities + 1));
    cudaMemcpyToSymbol(d_col_idx, h_col_idx.data(), sizeof(int) * h_col_idx.size());
    cudaMemcpyToSymbol(d_weights, h_weights.data(), sizeof(int) * h_weights.size());

    int *d_pop_city, *d_prime, *d_elder, *d_path_output, *d_path_lengths, *d_drop_output, *d_drop_lengths;
    cudaMalloc(&d_pop_city, sizeof(int) * num_populated);
    cudaMalloc(&d_prime, sizeof(int) * num_populated);
    cudaMalloc(&d_elder, sizeof(int) * num_populated);
    cudaMalloc(&d_path_output, sizeof(int) * MAX_PATH_LEN * num_populated);
    cudaMalloc(&d_path_lengths, sizeof(int) * num_populated);
    cudaMalloc(&d_drop_output, sizeof(int) * 3 * MAX_DROPS_PER_THREAD * num_populated);
    cudaMalloc(&d_drop_lengths, sizeof(int) * num_populated);

    cudaMemcpy(d_pop_city, h_pop_city.data(), sizeof(int) * num_populated, cudaMemcpyHostToDevice);
    cudaMemcpy(d_prime, h_prime.data(), sizeof(int) * num_populated, cudaMemcpyHostToDevice);
    cudaMemcpy(d_elder, h_elder.data(), sizeof(int) * num_populated, cudaMemcpyHostToDevice);


    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    long long max_cycles = static_cast<long long>(prop.clockRate) * 1000LL * 540LL;


    int blockSize = 128;
    int gridSize = (num_populated + blockSize - 1) / blockSize;
    assignPeopleKernel<<<gridSize, blockSize>>>(
        d_pop_city, d_prime, d_elder, num_populated,
        d_path_output, d_path_lengths, d_drop_output, d_drop_lengths, max_cycles
    );
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();  // Check for launch errors
    if (err != cudaSuccess) {
        printf("CUDA launch error: %s\n", cudaGetErrorString(err));
    }
    //printf("here");
    vector<int> path_output(MAX_PATH_LEN * num_populated);
    vector<int> path_lengths(num_populated);
    vector<int> drop_output(3 * MAX_DROPS_PER_THREAD * num_populated);
    vector<int> drop_lengths(num_populated);

    cudaMemcpy(path_output.data(), d_path_output, sizeof(int) * MAX_PATH_LEN * num_populated, cudaMemcpyDeviceToHost);
    cudaMemcpy(path_lengths.data(), d_path_lengths, sizeof(int) * num_populated, cudaMemcpyDeviceToHost);
    cudaMemcpy(drop_output.data(), d_drop_output, sizeof(int) * 3 * MAX_DROPS_PER_THREAD * num_populated, cudaMemcpyDeviceToHost);
    cudaMemcpy(drop_lengths.data(), d_drop_lengths, sizeof(int) * num_populated, cudaMemcpyDeviceToHost);



    
    for (int i = 0; i < num_populated; i++) {
        for (int j = 0; j < path_lengths[i]; j++) outfile << (j ? " " : "") << path_output[i * MAX_PATH_LEN + j];
        outfile << "\n";
    }
    for (int i = 0; i < num_populated; i++) {
        for (int j = 0; j < drop_lengths[i]; j++) {
            int base = i * MAX_DROPS_PER_THREAD * 3 + j * 3;
            outfile << (j ? "" : "") << drop_output[base] << " " << drop_output[base + 1] << " " << drop_output[base + 2] << "\n";
        }
    }
    
    return 0;
}
