#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
using namespace std;
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <omp.h>
#include <mpi.h>
#include <cstdlib>

int M, N;
int P1=1,P2=1;

double X1=0.0,X2=4.0;
double Y1=-2.0,Y2=2.0;
double h1=0.0,h2=0.0,eps=0.0;

double v0(double x,double y){return sin(x+y);}

inline int index(int i,int j,int n){return i*n+j;}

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

struct shuju {vector<double> Q,F,rhs,diagonal;int firstR,firstC,rows,cols;};

void Choose(int nprocs,int& p1,int& p2)
{
    const int m=M-1, n=N-1;
    double best=1e100;
    bool found=false;
    for(int d=1;d*d<=nprocs;++d)
    {
        if(nprocs%d!=0) continue;
        const int q=nprocs/d;
        const int cand[2][2]={{d,q},{q,d}};
        for(int c=0;c<2;++c)
        {
            const int a=cand[c][0], b=cand[c][1];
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
    const int px=rank/P2, py=rank%P2;
    const int m=M-1, n=N-1;
    const int em=m/P1, rm=m%P1;
    const int en=n/P2, rn=n%P2;
    rows=em+(px<rm?1:0);
    cols=en+(py<rn?1:0);
    firstR=px*em+min(px,rm);
    firstC=py*en+min(py,rn);
}

void diedai(shuju& problem,int rank,int nprocs)
{
    Region(rank,problem.firstR,problem.firstC,problem.rows,problem.cols);
    const int in=problem.cols;
    const int count=problem.rows*problem.cols;

    problem.Q.assign(count,0);
    problem.F.assign(count,0);
    problem.rhs.assign(count,0);
    problem.diagonal.assign(count,0);

    const double c=h1*h2;

    for(int i=0;i<problem.rows;++i)
    {
        const int gi=problem.firstR+i+1;
        const double xc=X1+gi*h1;
        for(int j=0;j<problem.cols;++j)
        {
            const int gj=problem.firstC+j+1, k=index(i,j,in);
            const double yc=Y1+gj*h2;
            const double area=cell(xc-0.5*h1,xc+0.5*h1,yc-0.5*h2,yc+0.5*h2);
            const double theta=min(1.0,max(0.0,area/c));
            problem.F[k]=theta;
            problem.Q[k]=(1.0-theta)/(eps*eps);
            problem.diagonal[k]=2.0/(h1*h1)+2.0/(h2*h2)+problem.Q[k];
            double rhs=problem.F[k]+problem.Q[k]*v0(xc,yc);
            const int di[4] = {-1, 1, 0, 0};
            const int dj[4] = {0, 0, -1, 1};
            for(int d=0; d<4; ++d)
            {
                const int ni = gi + di[d];
                const int nj = gj + dj[d];
                if(ni==0 || ni==M || nj==0 || nj==N)
                {
                    const double xb = X1 + ni*h1;
                    const double yb = Y1 + nj*h2;
                    const double h = (d<2) ? h1 : h2;
                    rhs += v0(xb,yb)/(h*h);
                }
            }
            problem.rhs[k] = rhs;
        }
    }
}

void gonge(const shuju& problem,const vector<double>& x,vector<double>& Ax,int rank,int nprocs)
{
    const int rows=problem.rows;
    const int cols=problem.cols;

    const int px=rank/P2;
    const int py=rank%P2;
    //需要替换虚拟拓扑，使用mpi库使得自行选择最优
    const int rank_im1=(px>0)?((px-1)*P2+py):MPI_PROC_NULL;
    const int rank_in1=(px<P1-1)?((px+1)*P2+py):MPI_PROC_NULL;
    const int rank_jm1=(py>0)?(px*P2+py-1):MPI_PROC_NULL;
    const int rank_jn1=(py<P2-1)?(px*P2+py+1):MPI_PROC_NULL;

    const int stride=cols+2;
    vector<double> halo((rows+2)*stride,0.0);
    for(int i=0;i<rows;++i)
    {
        for(int j=0;j<cols;++j)
        {
            halo[(i+1)*stride+(j+1)]=x[index(i,j,cols)];
        }
    }

    vector<double> send_im1(cols),send_in1(cols);
    vector<double> recv_im1(cols),recv_in1(cols);
    vector<double> send_jm1(rows),send_jn1(rows);
    vector<double> recv_jm1(rows),recv_jn1(rows);

    for(int j=0;j<cols;++j)
    {
        send_im1[j]=x[index(0,j,cols)];
        send_in1[j]=x[index(rows-1,j,cols)];
    }
    for(int i=0;i<rows;++i)
    {
        send_jm1[i]=x[index(i,0,cols)];
        send_jn1[i]=x[index(i,cols-1,cols)];
    }

    MPI_Request reqs[8];
    int reqn=0;
    if(rank_im1!=MPI_PROC_NULL)//这里就不需要做了
        MPI_Irecv(recv_im1.data(),cols,MPI_DOUBLE,rank_im1,0,MPI_COMM_WORLD,&reqs[reqn++]);
    if(rank_in1!=MPI_PROC_NULL)
        MPI_Irecv(recv_in1.data(),cols,MPI_DOUBLE,rank_in1,1,MPI_COMM_WORLD,&reqs[reqn++]);
    if(rank_jm1!=MPI_PROC_NULL)
        MPI_Irecv(recv_jm1.data(),rows,MPI_DOUBLE,rank_jm1,2,MPI_COMM_WORLD,&reqs[reqn++]);
    if(rank_jn1!=MPI_PROC_NULL)
        MPI_Irecv(recv_jn1.data(),rows,MPI_DOUBLE,rank_jn1,3,MPI_COMM_WORLD,&reqs[reqn++]);
    if(rank_im1!=MPI_PROC_NULL)
        MPI_Isend(send_im1.data(),cols,MPI_DOUBLE,rank_im1,1,MPI_COMM_WORLD,&reqs[reqn++]);
    if(rank_in1!=MPI_PROC_NULL)
        MPI_Isend(send_in1.data(),cols,MPI_DOUBLE,rank_in1,0,MPI_COMM_WORLD,&reqs[reqn++]);
    if(rank_jm1!=MPI_PROC_NULL)
        MPI_Isend(send_jm1.data(),rows,MPI_DOUBLE,rank_jm1,3,MPI_COMM_WORLD,&reqs[reqn++]);
    if(rank_jn1!=MPI_PROC_NULL)
        MPI_Isend(send_jn1.data(),rows,MPI_DOUBLE,rank_jn1,2,MPI_COMM_WORLD,&reqs[reqn++]);
//先执行这些查询，设置Ax的双重循环计算绝大部分，此时还没有邻居的收据，然后收到来自邻居的，

//以数据收发代替计算，把数据收发过程隐藏在计算中




    //if(reqn>0)
    //    MPI_Waitall(reqn,reqs,MPI_STATUSES_IGNORE);

    //尽量不在循环内写if，会快

    for(int j=0;j<cols;++j)//把收到的放进halo//把if放到for外面
    {
        if(rank_im1!=MPI_PROC_NULL)
            halo[j+1]=recv_im1[j];
        if(rank_in1!=MPI_PROC_NULL)
            halo[(rows+1)*stride+(j+1)]=recv_in1[j];
    }
    for(int i=0;i<rows;++i)//一样//可以自定义mpi数据类型
    {
        if(rank_jm1!=MPI_PROC_NULL)
            halo[(i+1)*stride]=recv_jm1[i];
        if(rank_jn1!=MPI_PROC_NULL)
            halo[(i+1)*stride+(cols+1)]=recv_jn1[i];
    }

    Ax.assign(rows*cols,0.0);//Ax和差分
    for(int i=0;i<rows;++i)
    {
        for(int j=0;j<cols;++j)
        {
            const int k=index(i,j,cols);
            const int hk=(i+1)*stride+(j+1);
            const double cen=halo[hk];
            const double left=halo[hk-stride];
            const double right=halo[hk+stride];
            const double bot=halo[hk-1];
            const double top=halo[hk+1];

            Ax[k]=(2.0*cen-left-right)/(h1*h1)+(2.0*cen-bot-top)/(h2*h2)+problem.Q[k]*cen;
        }
    }
}


void gonge(const shuju& problem,const vector<double>& x,vector<double>& Ax,int rank,int nprocs)
{
    const int rows=problem.rows;
    const int cols=problem.cols;
    const int stride=cols+2;

    // 1. 查询相邻进程
    int rank_im1,rank_in1,rank_jm1,rank_jn1;

    MPI_Cart_shift(cart_comm,0,1,&rank_im1,&rank_in1);
    MPI_Cart_shift(cart_comm,1,1,&rank_jm1,&rank_jn1);

    // 2. 建立halo数组
    vector<double> halo((rows+2)*stride,0.0);

    for(int i=0;i<rows;++i)
        for(int j=0;j<cols;++j)
            halo[(i+1)*stride+j+1]=x[index(i,j,cols)];

    Ax.resize(rows*cols);
    MPI_Request reqs[8];

    // 3. 接收四个方向的数据
    MPI_Irecv(halo.data()+1,
              cols,MPI_DOUBLE,rank_im1,0,
              cart_comm,&reqs[0]);

    MPI_Irecv(halo.data()+(rows+1)*stride+1,
              cols,MPI_DOUBLE,rank_in1,1,
              cart_comm,&reqs[1]);

    MPI_Irecv(halo.data()+stride,
              1,column_type,rank_jm1,2,
              cart_comm,&reqs[2]);

    MPI_Irecv(halo.data()+stride+cols+1,
              1,column_type,rank_jn1,3,
              cart_comm,&reqs[3]);

    // 4. 发送四个方向的数据
    MPI_Isend(halo.data()+stride+1,
              cols,MPI_DOUBLE,rank_im1,1,
              cart_comm,&reqs[4]);

    MPI_Isend(halo.data()+rows*stride+1,
              cols,MPI_DOUBLE,rank_in1,0,
              cart_comm,&reqs[5]);

    MPI_Isend(halo.data()+stride+1,
              1,column_type,rank_jm1,3,
              cart_comm,&reqs[6]);

    MPI_Isend(halo.data()+stride+cols,
              1,column_type,rank_jn1,2,
              cart_comm,&reqs[7]);

    // 5. 单个节点的五点差分计算
    auto calc=[&](int k,const double* u,int s,int hk)
    {
        const double cen=u[hk];
        const double left=u[hk-s];
        const double right=u[hk+s];
        const double bot=u[hk-1];
        const double top=u[hk+1];

        Ax[k]=(2.0*cen-left-right)/(h1*h1)
             +(2.0*cen-bot-top)/(h2*h2)
             +problem.Q[k]*cen;
    };

    // 6. 通信期间计算内部节点
    for(int i=1;i<rows-1;++i)
        for(int j=1;j<cols-1;++j)
        {
            const int k=index(i,j,cols);
            calc(k,x.data(),cols,k);
        }

    // 7. 等待通信完成
    MPI_Waitall(8,reqs,MPI_STATUSES_IGNORE);

    // 8. 计算子区域边缘节点
    auto edge=[&](int i,int j)
    {
        calc(index(i,j,cols),halo.data(),
             stride,(i+1)*stride+j+1);
    };

    // 第一行
    for(int j=0;j<cols;++j)
        edge(0,j);

    // 最后一行
    if(rows>1)
        for(int j=0;j<cols;++j)
            edge(rows-1,j);

    // 第一列，不重复计算角点
    for(int i=1;i<rows-1;++i)
        edge(i,0);

    // 最后一列，不重复计算角点
    if(cols>1)
        for(int i=1;i<rows-1;++i)
            edge(i,cols-1);
}







double neiji(const vector<double>& a,const vector<double>& b)
{
    double loc=0.0, glo=0.0;
    for(size_t i=0;i<a.size();++i) {loc+=a[i]*b[i];}
    loc*=h1*h2;
    MPI_Allreduce(&loc,&glo,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    return glo;
}

const double delta=2e-5;

int solve(const shuju& problem,vector<double>& x,int rank,int nprocs)//Ax=b
{
    const int count=problem.rows*problem.cols;
    //创建数组
    x.assign(count,0.0);
    vector<double> r=problem.rhs,z(count),p(count),Ap,xold(count);
    double predot=0.0, dd=numeric_limits<double>::infinity();
    bool restart=false;
    int iter=0, restarts=0;
    const int max_iter=max(1,(M-1)*(N-1));

    gonge(problem,x,Ap,rank,nprocs);

    double Jprev=0.5*neiji(x,Ap)-neiji(problem.rhs,x);

    while(dd>=delta && iter<max_iter)
    {
        for(int i=0;i<count;++i) {z[i]=r[i]/problem.diagonal[i];}

        const double rho=neiji(r,z);//rho=sum dot in all mpi pro

        if(iter==0 || restart){p=z;restart=false;}
        else
        {
            const double beta=rho/predot;
            for(int i=0;i<count;++i)p[i]=z[i]+beta*p[i];
        }

        gonge(problem,p,Ap,rank,nprocs);

        const double pAp=neiji(p,Ap);//global dot (p,Ap)
        //检查STD error
        if(!(pAp>0.0) || !isfinite(pAp)) break;

        const double alpha=rho/pAp;//本轮步长

        xold=x;
        for(int i=0;i<count;++i)
        {
            x[i]+=alpha*p[i];
            r[i]-=alpha*Ap[i];
        }

        double local_d2=0.0;
        for(int i=0;i<count;++i){const double d=x[i]-xold[i];local_d2+=d*d;}//不需要*h1h2，因为后面有dd
        double global_d2=0.0;
        MPI_Allreduce(&local_d2,&global_d2,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        dd=sqrt(h1*h2*global_d2);
        ++iter;

        gonge(problem,x,Ap,rank,nprocs);
        const double J=0.5*neiji(x,Ap)-neiji(problem.rhs,x);
        const double jtol=1e-10*max(1.0,abs(Jprev));
        if(J>Jprev+jtol)
        {
            x=xold;
            gonge(problem,x,Ap,rank,nprocs);
            for(int i=0;i<count;++i)r[i]=problem.rhs[i]-Ap[i];
            predot=0.0;
            restart=true;
            dd=numeric_limits<double>::infinity();
            ++restarts;
            continue;
        }
        Jprev=J;
        predot=rho;
    }
    if(rank==0)
    {
        cout<<"MPI processes: "<<nprocs<<"\n"<<"Iterations: "<<iter<<"\n";
        cout<<(dd<delta?"Converged 收敛":"Not converged")<<" (delta="<<delta<<")\n";
        cout<<"restarts: "<<restarts<<"\n";//打印由于能量函数上升而重启迭代的次数
    }
    return iter;
}

int main(int argc,char** argv)
{
    MPI_Init(&argc,&argv);//初始化mpi环境
    int rank,nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);

    M=atoi(argv[1]);
    N=atoi(argv[2]);

    Choose(nprocs,P1,P2);
    if(P1==0 || P2==0)
    {
        if(rank==0) cerr<<"No Choose.\n";
        MPI_Finalize();
        return 1;
    }

    if(rank==0) cout<<"2D process grid: "<<P1<<" x "<<P2<<"\n";

    h1=(X2-X1)/M;
    h2=(Y2-Y1)/N;
    const double h=max(h1,h2);
    eps=h*h;
    shuju problem;
    diedai(problem,rank,nprocs);
    vector<double> x;
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0=MPI_Wtime();
    const int res=solve(problem,x,rank,nprocs);
    MPI_Barrier(MPI_COMM_WORLD);
    const double t1=MPI_Wtime()-t0;
    



    int meta[4]={problem.firstR,problem.firstC,problem.rows,problem.cols};
    vector<int> allmeta,counts,displs;
    vector<double> packed,full;
    if(rank==0) allmeta.resize(4*nprocs);
   ///Gather all data to rank 0
    MPI_Gather(meta,4,MPI_INT,rank==0?allmeta.data():nullptr,4,MPI_INT,0,MPI_COMM_WORLD);
    if(rank==0)
    {
        counts.resize(nprocs);
        displs.resize(nprocs);
        int off=0;
        for(int r=0;r<nprocs;++r)
        {
            //Gatherv需要知道每个rank要发多少个double，以及它们放进packed的起点
            counts[r]=allmeta[4*r+2]*allmeta[4*r+3];
            displs[r]=off;
            off+=counts[r];
        }
        packed.resize(off);
        full.resize((M-1)*(N-1));//让每个mpi打开自己的文件，在文件名中标明。。。
    }
    //再收集每个进程长度可能不同的局部解；packed 先按 rank 顺序紧密存放各子块。
    MPI_Gatherv(x.data(),problem.rows*problem.cols,MPI_DOUBLE,rank==0?packed.data():nullptr,rank==0?counts.data():nullptr,rank==0?displs.data():nullptr,MPI_DOUBLE,0,MPI_COMM_WORLD);


    //2D
    if(rank==0)
    {
        int off=0;
        for(int r=0;r<nprocs;++r)
        {
            const int firstR=allmeta[4*r],firstC=allmeta[4*r+1];
            const int rows=allmeta[4*r+2],cols=allmeta[4*r+3];
            for(int i=0;i<rows;++i)
            {
                for(int j=0;j<cols;++j)
                {
                    full[index(firstR+i,firstC+j,N-1)]=packed[off+index(i,j,cols)];
                }
            }
            off+=rows*cols;
        }
    }
    if(rank==0)
    {
        cout<<fixed<<setprecision(8);
        cout<<"Solve time: "<<t1<<" s\n";
        FILE* f=fopen("solution-mpi.txt","w");
        if(!f)cerr<<"Can't create solution-mpi.txt\n";
        else
        {
            fprintf(f,"# M N X1 X2 Y1 Y2\n%d %d %.17g %.17g %.17g %.17g\n# x y solution\n",M,N,X1,X2,Y1,Y2);
            for(int i=0;i<=M;++i)
            {
                double xx=X1+i*h1;
                for(int j=0;j<=N;++j)
                {
                    double yy=Y1+j*h2;
                    double val=v0(xx,yy);
                    if(i>0 && i<M && j>0 && j<N)
                    {
                        val=full[index(i-1,j-1,N-1)];
                    }
                    // 写入全部网格点：内部点用求得的解，边界点保留上面的 v0。
                    fprintf(f,"%.17g %.17g %.17g\n",xx,yy,val);
                }
            }
            fclose(f); cout<<"Saved solution-mpi.txt\n";
        }
    }
    MPI_Finalize();
    return 0;
}






