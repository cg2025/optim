// Optional acceleration of the four greedy rules for large repeated studies.
// The Python caller supplies the unchanged order and checks the assignments.
#include <cstdint>
#include <vector>
extern "C" void stage1_pack(int n, const int64_t* d, const int64_t* cap,
                            const int64_t* order, int best, int64_t* a) {
    std::vector<int64_t> free(3*n);
    int used=0;
    for (int pos=0; pos<n; ++pos) {
        int j=order[pos], choice=-1;
        const auto *job=d+3*j;
        double lowest=0.;
        for (int k=0; k<used; ++k) {
            const auto *f=free.data()+3*k;
            if (f[0]<job[0] || f[1]<job[1] || f[2]<job[2]) continue;
            if (!best) { choice=k; break; }
            double score=double(f[0]-job[0])/cap[0]+double(f[1]-job[1])/cap[1]+double(f[2]-job[2])/cap[2];
            if (choice<0 || score<lowest) { choice=k; lowest=score; }
        }
        if (choice<0) {
            choice=used++;
            for (int r=0; r<3; ++r) free[3*choice+r]=cap[r];
        }
        for (int r=0; r<3; ++r) free[3*choice+r]-=job[r];
        a[j]=choice;
    }
}
