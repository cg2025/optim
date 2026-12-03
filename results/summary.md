# Results summary


## Node type G2

Mean nodes used per instance group:

| group     |   volume LB |   first_fit |   best_fit |   first_fit_decreasing |   best_fit_decreasing |   ilp |
|:----------|------------:|------------:|-----------:|-----------------------:|----------------------:|------:|
| snapshots |        8.2  |        8.2  |       8.2  |                   8.2  |                  8.2  |  8.2  |
| n=25      |        4    |        4    |       4    |                   4    |                  4    |  4    |
| n=50      |        7.33 |        7.33 |       7.33 |                   7.33 |                  7.33 |  7.33 |
| n=100     |       14.33 |       14.33 |      14.33 |                  14.67 |                 14.67 | 14.33 |
| n=200     |       27.33 |       27.33 |      27.33 |                  28    |                 28    | 27.33 |
| n=400     |       53    |       53    |      53    |                  54.67 |                 54.67 | 53    |


Mean % more nodes than the ILP solution:

| group     |   first_fit |   best_fit |   first_fit_decreasing |   best_fit_decreasing |
|:----------|------------:|-----------:|-----------------------:|----------------------:|
| snapshots |           0 |          0 |                   0    |                  0    |
| n=25      |           0 |          0 |                   0    |                  0    |
| n=50      |           0 |          0 |                   0    |                  0    |
| n=100     |           0 |          0 |                   2.38 |                  2.38 |
| n=200     |           0 |          0 |                   2.47 |                  2.47 |
| n=400     |           0 |          0 |                   3.13 |                  3.13 |


ILP solve stats:

| group     |   instances |   optimal |   mean_time_s |   max_time_s |   mean_vars |
|:----------|------------:|----------:|--------------:|-------------:|------------:|
| snapshots |           5 |         5 |          0.01 |         0.01 |      400.2  |
| n=25      |           3 |         3 |          0    |         0    |       98    |
| n=50      |           3 |         3 |          0.01 |         0.01 |      350.67 |
| n=100     |           3 |         3 |          0.02 |         0.02 |     1352    |
| n=200     |           3 |         3 |          0.11 |         0.11 |     5133.67 |
| n=400     |           3 |         3 |          0.52 |         0.55 |    19874.7  |


Mean per-node utilisation (GPU / RAM):

| method               |   gpu_util |   mem_util |
|:---------------------|-----------:|-----------:|
| first_fit            |      0.921 |      0.634 |
| best_fit             |      0.921 |      0.634 |
| first_fit_decreasing |      0.91  |      0.627 |
| best_fit_decreasing  |      0.91  |      0.627 |
| ilp                  |      0.921 |      0.634 |


## Node type V100M16

Mean nodes used per instance group:

| group     |   volume LB |   first_fit |   best_fit |   first_fit_decreasing |   best_fit_decreasing |    ilp |
|:----------|------------:|------------:|-----------:|-----------------------:|----------------------:|-------:|
| snapshots |       13.2  |       15.2  |      15.2  |                  14.6  |                 14.6  |  13.2  |
| n=25      |        7.67 |        8.67 |       8.67 |                   8.67 |                  8.67 |   7.67 |
| n=50      |       14.33 |       14.67 |      15    |                  16    |                 16    |  14.67 |
| n=100     |       26.67 |       29    |      29.33 |                  31    |                 30.33 |  27.67 |
| n=200     |       51.33 |       56    |      56.33 |                  61.67 |                 60    |  53.67 |
| n=400     |      102.67 |      111    |     111.33 |                 123    |                119.33 | 111    |


Mean % more nodes than the ILP solution:

| group     |   first_fit |   best_fit |   first_fit_decreasing |   best_fit_decreasing |
|:----------|------------:|-----------:|-----------------------:|----------------------:|
| snapshots |       15.16 |      15.16 |                  10.55 |                 10.55 |
| n=25      |       13.1  |      13.1  |                  13.69 |                 13.69 |
| n=50      |        0    |       2.22 |                   9.05 |                  9.05 |
| n=100     |        4.9  |       6.09 |                  12.28 |                  9.94 |
| n=200     |        4.36 |       4.99 |                  14.93 |                 11.84 |
| n=400     |        0    |       0.3  |                  10.82 |                  7.52 |


ILP solve stats:

| group     |   instances |   optimal |   mean_time_s |   max_time_s |   mean_vars |
|:----------|------------:|----------:|--------------:|-------------:|------------:|
| snapshots |           5 |         5 |          0.09 |         0.14 |      641.2  |
| n=25      |           3 |         3 |          0.11 |         0.29 |      186    |
| n=50      |           3 |         3 |          0.02 |         0.02 |      643    |
| n=100     |           3 |         2 |         44.6  |       120.04 |     2484.33 |
| n=200     |           3 |         0 |        120.53 |       120.68 |     9585.67 |
| n=400     |           3 |         0 |        120.68 |       120.75 |    38073.7  |


Mean per-node utilisation (GPU / RAM):

| method               |   gpu_util |   mem_util |
|:---------------------|-----------:|-----------:|
| first_fit            |      0.843 |      0.852 |
| best_fit             |      0.838 |      0.846 |
| first_fit_decreasing |      0.807 |      0.814 |
| best_fit_decreasing  |      0.817 |      0.824 |
| ilp                  |      0.9   |      0.908 |


## Overall (all node types and instances)

| method               |   instances |   matches_ilp |   total_extra_nodes |   mean_pct_over_ilp |   max_pct_over_ilp |
|:---------------------|------------:|--------------:|--------------------:|--------------------:|-------------------:|
| first_fit            |          40 |            27 |                  24 |                3.57 |              30.77 |
| best_fit             |          40 |            25 |                  28 |                3.9  |              30.77 |
| first_fit_decreasing |          40 |            15 |                  92 |                6.48 |              28.57 |
| best_fit_decreasing  |          40 |            15 |                  74 |                5.82 |              28.57 |
