#include <algorithm>
#include <cmath>
#include <cstdio>
using namespace std;
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <mpi.h>
#include <cstdlib>
#include <cerrno>
#include <sys/stat.h>

int M, N;
int P1=1,P2=1;

MPI_Comm cart_comm=MPI_COMM_NULL;
MPI_Datatype column_type=MPI_DATATYPE_NULL;

double X1=0.0,X2=4.0;
double Y1=-2.0,Y2=2.0;
double h1=0.0,h2=0.0,eps=0.0;

double v0(double x,double y){return sin(x+y);}

// 带边框数组统一采用行优先存储。i,j 是本地含边框下标。
inline size_t index(int i,int j,int stride){return static_cast<size_t>(i)*stride+j;}

double tiaodai(double x,double y_bot, double y_top)
{
    if(x<=1.0 || x>=3.0 || y_bot>=y_top) return 0.0;
    const double y=0.5*sqrt(max(0.0, x*x - 1.0));
    const double a=max(y_bot,-y);
    const double b=min(y_top,y);
    return max(0.0,b-a);
}

const int as=200;
double cell(double x_left,double x_right,double y_bot, double y_top)
{
    const double xa=max(x_left, X1);
    const double xb=min(x_right,X2);
    const double ya = max(y_bot,Y1);
    const double yb = min(y_top,Y2);
    if(xa>=xb || ya>=yb) {return 0.0;}
    const double dx=(xb-xa)/as;
    double area=0.0;
    for(int q=0;q<as;++q)
    {
        const double x=xa+(q+0.5)*dx;
        area += tiaodai(x,ya,yb)*dx;
    }
    return area;
}

struct shuju//Stores the local grid, finite-difference coefficients, topology, and communication parameters
{
    vector<double> Q,F,rhs,diagonal;
    int firstR,firstC,rows,cols,stride;
    size_t size;
    int coords[2],neighbors[4],counts[4];
    MPI_Aint send_offsets[4],recv_offsets[4]; 
    MPI_Datatype types[4];
};

struct saveresult//Stores the iteration count, restart count, final norm, and convergence status
{
    int iter,restarts;
    double dd;
    bool converged;
};

void Choose(int nprocs,int& p1,int& p2)
{
    const int m=M-1, n=N-1;
    double best=1e100;
    bool found=false;
    for(int d=1;d<=nprocs/d;++d)
    {
        if(nprocs%d!=0) continue;
        const int q=nprocs/d;
        const int cand[2][2]={{d,q},{q,d}};
        for(int c=0;c<2;++c)
        {
            const int a=cand[c][0], b=cand[c][1];
            if(a>m || b>n) continue; // 避免空子域
            const int em=m/a, rm=m%a;
            const int en=n/b, rn=n%b;
            double minbl=1e100, maxbl=0.0;
            for(int px=0;px<a;++px)
            {
                const int rows=em+(px<rm?1:0);
                const int xnode=rows+1+(px==a-1?1:0);
                for(int py=0;py<b;++py)
                {
                    const int cols=en+(py<rn?1:0);
                    const int ynode=cols+1+(py==b-1?1:0);
                    const double bl=static_cast<double>(xnode)/ynode;
                    minbl=min(minbl,bl);
                    maxbl=max(maxbl,bl);
                }
            }
            if(minbl<0.5 || maxbl>2.0) continue;
            const double score=fabs(log((static_cast<double>(m)/a)/(static_cast<double>(n)/b)));
            if(score<best)
            {
                best=score;
                p1=a;
                p2=b;
                found=true;
            }
        }
    }
    if(!found){p1=0;p2=0;}
}

void Region(int rank,int& firstR,int& firstC,int& rows,int& cols)
{
    int coords[2];
    MPI_Cart_coords(cart_comm,rank,2,coords);
    const int px=coords[0], py=coords[1];
    const int m=M-1, n=N-1;
    const int em=m/P1, rm=m%P1;
    const int en=n/P2, rn=n%P2;
    rows=em+(px<rm?1:0);
    cols=en+(py<rn?1:0);
    firstR=px*em+min(px,rm);
    firstC=py*en+min(py,rn);
}

void diedai(shuju& problem,int rank)
{
    Region(rank,problem.firstR,problem.firstC,problem.rows,problem.cols);
    MPI_Cart_coords(cart_comm,rank,2,problem.coords);
    problem.stride=problem.cols+2;
    problem.size=static_cast<size_t>(problem.rows+2)*problem.stride;
    problem.Q.assign(problem.size,0.0);
    problem.F.assign(problem.size,0.0);
    problem.rhs.assign(problem.size,0.0);
    problem.diagonal.assign(problem.size,0.0);

    const double c=h1*h2;
    const int di[4]={-1,1,0,0};
    const int dj[4]={0,0,-1,1};

    for(int i=1;i<=problem.rows;++i)
    {
        const int gi=problem.firstR+i;
        const double xc=X1+gi*h1;
        for(int j=1;j<=problem.cols;++j)
        {
            const int gj=problem.firstC+j;
            const size_t k=index(i,j,problem.stride);
            const double yc=Y1+gj*h2;
            const double area=cell(xc-0.5*h1,xc+0.5*h1,yc-0.5*h2,yc+0.5*h2);
            const double theta=min(1.0,max(0.0,area/c));
            problem.F[k]=theta;
            problem.Q[k]=(1.0-theta)/(eps*eps);
            problem.diagonal[k]=2.0/(h1*h1)+2.0/(h2*h2)+problem.Q[k];

            double rhs=problem.F[k]+problem.Q[k]*v0(xc,yc);
            for(int d=0;d<4;++d)
            {
                const int ni=gi+di[d], nj=gj+dj[d];
                if(ni==0 || ni==M || nj==0 || nj==N)
                {
                    const double xb=X1+ni*h1, yb=Y1+nj*h2;
                    const double h=(d<2)?h1:h2;
                    rhs+=v0(xb,yb)/(h*h);
                }
            }
            problem.rhs[k]=rhs;
        }
    }
}

// 30、45 min：只在初始化时查询邻居、定义列类型并计算通信偏移。
// Cartesian 邻居顺序固定为：第0维负/正，第1维负/正。
// 非周期边界处 MPI_Cart_shift 自动给出 MPI_PROC_NULL。
void init_exchange(shuju& problem)
{
    MPI_Cart_shift(cart_comm,0,1,&problem.neighbors[0],&problem.neighbors[1]);
    MPI_Cart_shift(cart_comm,1,1,&problem.neighbors[2],&problem.neighbors[3]);

    const int rows=problem.rows, cols=problem.cols, s=problem.stride;

    // 一行 cols 个 double 连续；一列 rows 个 double 相隔 s 个元素。
    // MPI_Type_vector(count,blocklength,stride,oldtype,newtype)
    MPI_Type_vector(rows,1,s,MPI_DOUBLE,&column_type);
    MPI_Type_commit(&column_type);

    problem.counts[0]=cols;
    problem.counts[1]=cols;
    problem.counts[2]=1;
    problem.counts[3]=1;
    problem.types[0]=MPI_DOUBLE;
    problem.types[1]=MPI_DOUBLE;
    problem.types[2]=column_type;
    problem.types[3]=column_type;

    // 发送基址是 x[1,1]，因此以下位移均相对于第一个内部节点。
    const size_t send_index[4]={0,index(rows-1,0,s),0,
                                 static_cast<size_t>(cols-1)};
    // 接收基址是 x[0,0]，数据直接写入外层 ghost 节点。
    // 不接收四个 ghost 角点，因为五点差分不会使用它们。
    const size_t recv_index[4]={index(0,1,s),index(rows+1,1,s),
                               index(1,0,s),index(1,cols+1,s)};
    for(int d=0;d<4;++d)
    {
        problem.send_offsets[d]=static_cast<MPI_Aint>(send_index[d])*sizeof(double);
        problem.recv_offsets[d]=static_cast<MPI_Aint>(recv_index[d])*sizeof(double);
    }
}

// 35、39、41、45、52、56、59 min：五点差分 Ax。
// 注意 x 不是 const：通信会更新 x 自己的 ghost 边框，但不会改变
// x 的内部未知量。Ax 同样已经分配边框，边框保持零。
// 不额外创建 halo、send 或 recv 数组，不做数据打包和复制。
void gonge(const shuju& problem,vector<double>& x,vector<double>& Ax)
{
    const int rows=problem.rows, cols=problem.cols, s=problem.stride;
    MPI_Request req;

    // MPI-3 的非阻塞邻居集合通信：一个调用完成四方向发送和接收。
    // 发送区域是内部边缘，接收区域是外层 ghost，实际内存区域不重叠。
    // 不使用 MPI_IN_PLACE；发送和接收基址不同。
    // MPI_PROC_NULL 对应的接收区域保持原有零值，不需要 if。
    MPI_Ineighbor_alltoallw(x.data()+index(1,1,s),
        problem.counts,problem.send_offsets,problem.types,
        x.data(),problem.counts,problem.recv_offsets,problem.types,
        cart_comm,&req);

    auto calc=[&](int i,int j)
    {
        const size_t k=index(i,j,s);
        const double cen=x[k];
        const double left=x[k-s],right=x[k+s];
        const double bot=x[k-1],top=x[k+1];
        Ax[k]=(2.0*cen-left-right)/(h1*h1)
             +(2.0*cen-bot-top)/(h2*h2)+problem.Q[k]*cen;
    };

    // 52 min：通信期间先处理所有严格内部节点，不访问接收边框。
    // 只读取 x 的内部值，只写 Ax；发送数据不能修改。
    for(int i=2;i<rows;++i)
        for(int j=2;j<cols;++j)
            calc(i,j);

    // 必须等待非阻塞通信结束才能读取收到的边框。
    // 一个邻居集合通信只有一个请求，故用 MPI_Wait，而非 MPI_Waitall。
    MPI_Wait(&req,MPI_STATUS_IGNORE);

    // 依次处理四条边，不在循环内部判断邻居，也不重复计算角点。
    // rows 或 cols 为 1 时的分支用于避免重复计算同一行/列。
    for(int j=1;j<=cols;++j)
        calc(1,j);
    if(rows>1)
        for(int j=1;j<=cols;++j)
            calc(rows,j);
    for(int i=2;i<rows;++i)
        calc(i,1);
    if(cols>1)
        for(int i=2;i<rows;++i)
            calc(i,cols);
}

double neiji(const shuju& problem,const vector<double>& a,const vector<double>& b)
{
    double loc=0.0,glo=0.0;
    const double area=h1*h2;
    for(int i=1;i<=problem.rows;++i)
        for(int j=1;j<=problem.cols;++j)
        {
            const size_t k=index(i,j,problem.stride);
            loc+=a[k]*b[k]*area;
        }
    MPI_Allreduce(&loc,&glo,1,MPI_DOUBLE,MPI_SUM,cart_comm);
    return glo;
}

const double delta=2e-5;

// PCG 数学公式与停止条件不变；所有向量统一使用带边框下标。
saveresult solve(const shuju& problem,vector<double>& x,int rank,int nprocs)
{
    const int rows=problem.rows, cols=problem.cols, s=problem.stride;
    const size_t count=problem.size; // 包含边框的分配长度，而不是未知数总量
    x.assign(count,0.0);
    vector<double> r=problem.rhs,z(count,0.0),p(count,0.0),Ap(count,0.0),xold(count,0.0);
    double predot=0.0,dd=numeric_limits<double>::infinity();
    bool restart=false;
    int iter=0,restarts=0;
    const long long max_iter=static_cast<long long>(M-1)*(N-1);
    const double area=h1*h2;

    gonge(problem,x,Ap);
    double Jprev=0.5*neiji(problem,x,Ap)-neiji(problem,problem.rhs,x);

    while(dd>=delta && iter<max_iter)
    {
        // D z = r，仅计算内部节点；边框不参与预条件。
        for(int i=1;i<=rows;++i)
            for(int j=1;j<=cols;++j)
            {
                const size_t k=index(i,j,s);
                z[k]=r[k]/problem.diagonal[k];
            }

        const double rho=neiji(problem,r,z);
        if(iter==0 || restart)
        {
            for(int i=1;i<=rows;++i)
                for(int j=1;j<=cols;++j)
                {
                    const size_t k=index(i,j,s);
                    p[k]=z[k];
                }
            restart=false;
        }
        else
        {
            const double beta=rho/predot;
            for(int i=1;i<=rows;++i)
                for(int j=1;j<=cols;++j)
                {
                    const size_t k=index(i,j,s);
                    p[k]=z[k]+beta*p[k];
                }
        }

        gonge(problem,p,Ap);
        const double pAp=neiji(problem,p,Ap);
        if(!(pAp>0.0) || !isfinite(pAp)) break;
        const double alpha=rho/pAp;

        // 同一循环保存旧值、更新解、更新残差，并累加离散范数平方。
        double local_d2=0.0;
        for(int i=1;i<=rows;++i)
            for(int j=1;j<=cols;++j)
            {
                const size_t k=index(i,j,s);
                xold[k]=x[k];
                x[k]+=alpha*p[k];
                r[k]-=alpha*Ap[k];
                const double d=x[k]-xold[k];
                local_d2+=d*d*area; // 61 min：h1*h2 在循环内乘，后面不再乘
            }

        double global_d2=0.0;
        MPI_Allreduce(&local_d2,&global_d2,1,MPI_DOUBLE,MPI_SUM,cart_comm);
        dd=sqrt(global_d2); // 公式(16)：||w^(k+1)-w^k||_E < delta
        ++iter;

        // 原有能量函数单调性检查以及重启机制保留。
        gonge(problem,x,Ap);
        const double J=0.5*neiji(problem,x,Ap)-neiji(problem,problem.rhs,x);
        const double jtol=1e-10*max(1.0,abs(Jprev));
        if(J>Jprev+jtol)
        {
            for(int i=1;i<=rows;++i)
                for(int j=1;j<=cols;++j)
                {
                    const size_t k=index(i,j,s);
                    x[k]=xold[k];
                }
            gonge(problem,x,Ap);
            for(int i=1;i<=rows;++i)
                for(int j=1;j<=cols;++j)
                {
                    const size_t k=index(i,j,s);
                    r[k]=problem.rhs[k]-Ap[k];
                }
            predot=0.0;
            restart=true;
            dd=numeric_limits<double>::infinity();
            ++restarts;
            continue;
        }
        Jprev=J;
        predot=rho;
    }

    const bool converged=dd<delta;
    if(rank==0)
    {
        cout<<"MPI processes: "<<nprocs<<"\n";
        cout<<"Iterations: "<<iter<<"\n";
        cout<<(converged?"Converged 收敛":"Not converged") <<" (delta="<<delta<<")\n";
        cout<<"restarts: "<<restarts<<"\n";
    }
    return {iter,restarts,dd,converged};
}

bool savelocal(const string& dir,const shuju& problem,const vector<double>& x,int rank)
{
    const int px=problem.coords[0], py=problem.coords[1];
    const string name=dir+"/solution_px"+to_string(px)+"_py"+to_string(py)+".txt";
    FILE* f=fopen(name.c_str(),"w");
    if(!f)
    {
        cerr<<"Rank "<<rank<<": cannot create "<<name<<"\n";
        return false;
    }

    const int ilo=problem.firstR+(px==0?0:1);
    const int ihi=problem.firstR+problem.rows+(px==P1-1?1:0);
    const int jlo=problem.firstC+(py==0?0:1);
    const int jhi=problem.firstC+problem.cols+(py==P2-1?1:0);

    fprintf(f,"# rank px py: %d %d %d\n",rank,px,py);
    fprintf(f,"# neighbors x- x+ y- y+: %d %d %d %d\n",problem.neighbors[0],problem.neighbors[1],problem.neighbors[2],problem.neighbors[3]);
    fprintf(f,"# owned interior: first_i first_j rows cols = %d %d %d %d\n", problem.firstR+1,problem.firstC+1,problem.rows,problem.cols);
    fprintf(f,"# written range: i_min i_max j_min j_max = %d %d %d %d\n",ilo,ihi,jlo,jhi);
    fprintf(f,"# global_i global_j x y solution\n");

    for(int gi=ilo;gi<=ihi;++gi)
    {
        const double xx=X1+gi*h1;
        for(int gj=jlo;gj<=jhi;++gj)
        {
            const double yy=Y1+gj*h2;
            double w;
            // 真正的 Dirichlet 外边界解是 v0，而非矩阵运算时的零延拓。
            if(gi==0 || gi==M || gj==0 || gj==N)
                w=v0(xx,yy);
            else
                w=x[index(gi-problem.firstR,gj-problem.firstC,problem.stride)];
            fprintf(f,"%d %d %.17g %.17g %.17g\n",gi,gj,xx,yy,w);
        }
    }
    const bool ok_before_close=!ferror(f);
    return fclose(f)==0 && ok_before_close;
}

bool saveglo(const string& dir,int nprocs,const saveresult& res,double t1)
{
    const string name=dir+"/global_info.txt";
    FILE* f=fopen(name.c_str(),"w");
    if(!f)
    {
        cerr<<"Can't create "<<name<<"\n";
        return false;
    }
    fprintf(f,"# Task 1 variant 12: global reconstruction metadata\n");
    fprintf(f,"M %d\nN %d\n",M,N);
    fprintf(f,"X1 %.17g\nX2 %.17g\nY1 %.17g\nY2 %.17g\n",X1,X2,Y1,Y2);
    fprintf(f,"h1 %.17g\nh2 %.17g\neps %.17g\n",h1,h2,eps);
    fprintf(f,"P1 %d\nP2 %d\nMPI_processes %d\n",P1,P2,nprocs);
    fprintf(f,"total_grid_points %lld\n",(static_cast<long long>(M)+1)*(static_cast<long long>(N)+1));
    fprintf(f,"delta %.17g\niterations %d\nrestarts %d\n",delta,res.iter,res.restarts);
    fprintf(f,"dd %.17g\nconverged %d\nsolve_time_seconds %.17g\n",res.dd,res.converged?1:0,t1);
    fprintf(f,"f 1\nintegration_strips %d\n",as);
    fprintf(f,"solver Jacobi-preconditioned conjugate gradient\n");
    fprintf(f,"boundary_function sin(x+y)\n");
    fprintf(f,"real_domain x^2-4*y^2>1 and 1<x<3\n");
    fprintf(f,"file_pattern solution_px{px}_py{py}.txt\n");
    fprintf(f,"data_columns global_i global_j x y solution\n");
    fprintf(f,"indices i=0..M j=0..N; no duplicated MPI ghost points\n");
    const bool ok_before_close=!ferror(f);
    return fclose(f)==0 && ok_before_close;
}

bool folder(const string& dir,int rank)
{
    int ok=1;
    if(rank==0)
    {
        if(mkdir(dir.c_str(),0775)!=0)
        {
            struct stat st;
            if(errno!=EEXIST || stat(dir.c_str(),&st)!=0 || !S_ISDIR(st.st_mode))
            {
                cerr<<"Can't create output directory: "<<dir<<"\n";
                ok=0;
            }
        }
    }
    MPI_Bcast(&ok,1,MPI_INT,0,cart_comm);
    return ok!=0;
}

int main(int argc,char** argv)
{
    MPI_Init(&argc,&argv);
    int rank,nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);
    M=atoi(argv[1]); N=atoi(argv[2]);
    
    Choose(nprocs,P1,P2);
    if(P1==0 || P2==0)
    {
        if(rank==0) cerr<<"No Choose.\n";
        MPI_Finalize();
        return 1;
    }

    int dims[2]={P1,P2}, periods[2]={0,0};
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,1,&cart_comm);
    MPI_Comm_rank(cart_comm,&rank);
    if(rank==0) cout<<"2D process grid: "<<P1<<" x "<<P2<<"\n";

    h1=(X2-X1)/M; h2=(Y2-Y1)/N;
    const double h=max(h1,h2);
    eps=h*h;
    shuju problem;
    diedai(problem,rank);
    init_exchange(problem);

    vector<double> x;
    MPI_Barrier(cart_comm);
    const double t0=MPI_Wtime();
    const saveresult res=solve(problem,x,rank,nprocs);
    MPI_Barrier(cart_comm);
    const double t1=MPI_Wtime()-t0;
    if(rank==0){cout<<fixed<<setprecision(8)<<"Solve time: "<<t1<<" s\n";}

    const string dir=(argc>=4)?string(argv[3]):"result_M"+to_string(M)+"_N"+to_string(N)+"_P"+to_string(nprocs)+"_"+to_string(P1)+"x"+to_string(P2);

    int all_ok=0;
    if(folder(dir,rank))
    {
        int local_ok=savelocal(dir,problem,x,rank)?1:0;
        MPI_Allreduce(&local_ok,&all_ok,1,MPI_INT,MPI_MIN,cart_comm);
        if(all_ok && rank==0){all_ok=saveglo(dir,nprocs,res,t1)?1:0;}
        MPI_Bcast(&all_ok,1,MPI_INT,0,cart_comm);
        if(rank==0 && all_ok)
        {
            cout<<"Saved "<<nprocs+1<<" txt\n";
            cout<<"Output directory: "<<dir<<"\n";
        }
    }
    if(!all_ok && rank==0) cerr<<"Output failed.\n";

    MPI_Type_free(&column_type);
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return all_ok?0:1;
}
