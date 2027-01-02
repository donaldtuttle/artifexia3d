"""Close a perspective render of a courtyard whose side walls meet behind the camera.

The walls continue as procedural board-formed concrete on measured planes, with a veiled key light.

Worked example. Constants marked as measured belong to one render. Copy the file and re-measure them for another.
"""
import cv2,numpy as np,sys
from scipy.optimize import least_squares
cv2.setNumThreads(2)
SRC=sys.argv[1] if len(sys.argv)>1 else ''
F,CX,HZ,SS,EYE,TOP,PB=896.,896.,645.,3,.25,2.87,.262
VPL,VPR=560.,1329.
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
lum=lambda c:c@np.array([.2126,.7152,.0722],np.float32)
A=lambda *v:np.array(v,np.float32)
def load():
    s=cv2.cvtColor(cv2.imread(SRC),cv2.COLOR_BGR2RGB).astype(np.float32)/255; h,w=s.shape[:2]
    sm=cv2.bilateralFilter(s,9,.02,4); s=np.where((np.abs(sm-s).max(2)<.014)[...,None],sm,s)
    lin=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4).astype(np.float32)
    lo=cv2.GaussianBlur(lin,(0,0),14); g=lum(lin)[...,None]; gl=lum(lo)[...,None]      # keep broad tint, drop edge fringing
    lin=.35*lin+.65*g*np.clip(lo/np.maximum(gl,1e-4),.8,1.25)
    k=ss(.72,1.0,cv2.GaussianBlur(s.min(2),(0,0),1)); return (lin*(1+1.3*k)[...,None]).astype(np.float32)
def up(l):
    l=np.log(l+2e-3); h,w=l.shape[:2]; l=cv2.resize(l,(w*SS,h*SS),interpolation=cv2.INTER_CUBIC); l+=.25*(l-cv2.GaussianBlur(l,(0,0),SS*.8))
    return np.maximum(np.exp(l)-2e-3,0).astype(np.float32)
def samp(i,x,y): return cv2.remap(i,((x+.5)*SS-.5).astype(np.float32),((y+.5)*SS-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
rng=np.random.default_rng(1966)
def tile(n,lo,hi,p=1.):
    f=np.fft.rfft2(rng.standard_normal((n,n))); ky=np.fft.fftfreq(n)[:,None]*n; kx=np.fft.rfftfreq(n)[None]*n; k=np.hypot(kx,ky)
    f*=np.where((k>=lo)&(k<=hi),1/np.maximum(k,1)**p,0); t=np.fft.irfft2(f,s=(n,n)); return (t/t.std()).astype(np.float32)
N1,N2,N3=tile(2048,2,1000),tile(1024,2,50),tile(2048,24,1000,.8)
def noise(t,x,y,sx,sy,a=0.,b=0.):
    n=t.shape[0]; return cv2.remap(t,((x*sx+a)%1*n).astype(np.float32),((y*sy+b)%1*n).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)

def masked(fn,m,*a,fill=0.):
    o=np.full(m.shape,fill,np.float32); n=int(m.sum())
    if not n: return o
    c=2048; rws=-(-n//c); q=[np.pad(np.broadcast_to(v,m.shape)[m],(0,rws*c-n),'edge').reshape(rws,c) for v in a]
    o[m]=fn(*q).ravel()[:n]; return o
class Wall:
    def __init__(w,VP,sgn,seams,hl,cols,tone,lin,fog):
        a=np.arctan((VP-CX)/F); w.a,w.sgn=a,sgn
        w.d=(np.sin(a),np.cos(a)); w.n=(sgn*np.cos(a),-sgn*np.sin(a)); w.hl,w.cols,w.fog=hl,cols,fog
        s=list(seams); r=np.random.default_rng(3+int(sgn))
        while s[-1]>-3: s.append(s[-1]-r.choice([.34,.42,.5,.38]))
        w.seams=np.array(sorted(s)); w.tk,w.tv=tone
        b=[];x=-3.2                                                  # individual formwork boards
        while x<9: b.append(x); x+=r.uniform(.045,.105)
        w.boards=np.array(b); w.btone=r.normal(0,1,len(b)+1).astype(np.float32); w.ptone=r.normal(0,1,(len(w.seams)+1,len(hl)+1)).astype(np.float32)
        w.r=r
    def hit(w,x,y,z):
        den=x*w.n[0]+z*w.n[1]; ok=den>1e-4; t=1/np.maximum(den,1e-4); return ok,t,(x*w.d[0]+z*w.d[1])*t,y*t
    def conc(w,s,h,foot,plain=False):
        fd=lambda f:1/(1+(foot*f)**2)
        nr=lambda v,arr:np.abs(v-arr[np.clip(np.searchsorted((arr[1:]+arr[:-1])/2,v),0,len(arr)-1)])
        b=w.btone[np.searchsorted(w.boards,s)]; p=w.ptone[np.searchsorted(w.seams,s),np.searchsorted(w.hl,h)]
        t=1+.07*b*fd(18)+.05*p
        t+=.085*noise(N2,s,h,.23,.17)+.07*noise(N1,s,h,.6,.35,.2,.6)                     # cloudy cement
        t+=.055*noise(N1,s,h,2.6,.16,.1,.3)*fd(30)                                       # vertical run-off streaks
        t+=.045*noise(N3,s,h,2.2,.22,.5,.2)*fd(120)                                       # wood grain
        t+=.05*noise(N3,s,h,1.1,1.1,.3,.8)*fd(300)+.03*noise(N3,s,h,3.3,3.3,.6,.1)*fd(900)
        pit=noise(N3,s,h,1.7,1.7,.9,.4); t*=1-.30*ss(2.7,3.6,pit)*fd(250)
        st=noise(N1,s,h,1.3,.10,.7,.5)                                                    # dark drips below each joint
        for q in w.hl: t*=1-.34*np.exp(-np.maximum(q-h,0)/.13)*(h<q)*ss(.1,1.8,st)
        t*=1-.22*ss(TOP-.5,TOP,h)*ss(-.3,1.6,st)
        def j(q,wd,dk): 
            ww=np.maximum(wd,foot*.7); return 1-dk*np.minimum(wd/ww,1)*np.exp(-(q/ww)**2)
        wob=.0004*noise(N2,s,h,.9,.9,.4,.1)+.00025*noise(N1,s,h,3.,3.,.2,.5)
        if plain: return np.maximum(t*j(nr(s*2.2,w.boards),.0016,.3),.04)
        t*=j(nr(s+wob,w.boards),.0015,.48); t*=j(nr(s+wob,w.seams),.0042,.80)
        t*=j(nr(h+wob,w.hl),.0038,.72)
        if plain: return np.maximum(t,.04)
        # tie holes: two rows per lift, paired in each panel, each with a weep stain
        i=np.clip(np.searchsorted(w.seams,s),1,len(w.seams)-1); a,c=w.seams[i-1],w.seams[i]; W_=c-a
        for hh in (.325,.67,.825,1.20,1.66,2.02,2.36):
            for fr in (.24,.72):
                sc=a+fr*W_+.015*np.sin(a*91+hh*40); r=np.hypot((s-sc),(h-hh)*1.25)
                e=np.maximum(foot,.0018); t*=1-.93*ss(1,0,(r-.0105)/e*.5+.5); t*=1-.20*np.exp(-((s-sc)/.009)**2)*np.exp(-np.maximum(hh-h,0)/.055)*(h<hh)
                t*=1+.10*np.exp(-((r-.0145)/.003)**2)*fd(120)
        return np.maximum(t,.04)
    def shade(w,s,h):
        v=np.interp(s,w.tk,w.tv); v=v*(1-.10*ss(1.2,TOP,h))*(.90+.10*ss(PB,PB+.25,h))
        return v
    def __call__(w,x,y,z,W,tint,floorfn):
        """returns colour + mask of what is seen on/through the wall plane, excluding sky and open floor."""
        ok,t,s,h=w.hit(x,y,z); ok=ok&(t<14)
        out=np.zeros(x.shape+(3,),np.float32); foot=np.maximum(t*t,1)*(2*np.pi/W)
        m=ok&(h>=PB)&(h<TOP); face=(masked(w.conc,m,s,h,foot)*w.shade(s,h)).astype(np.float32)
        # parapet catches the sky
        face*=1+.35*ss(TOP-.022,TOP-.012,h)
        out[m]=(face[...,None]*tint)[m]
        # undercroft: ray carries on behind the wall plane. p=t*(1+d)
        u=ok&(h<PB)&(h*1.0>-EYE)
        dsof=np.where(h>1e-4,PB/np.maximum(h,1e-4)-1,1e9); dfl=np.where(h<-1e-4,EYE/np.maximum(-h,1e-4)-1,1e9); BK=3.2
        d=np.minimum(np.minimum(dsof,dfl),BK); lit=w.sgn>0
        bk=np.where(d>=BK,w.fog*(1-.35*ss(-.06,.06,h)),0)
        so=np.where((dsof<=dfl)&(dsof<BK),w.fog*.16+ (.05 if lit else .018)*np.exp(-d/.25),0)
        v=(bk+so)[...,None]*A(.94,1.,1.05)
        fl=(dfl<dsof)&(dfl<BK)
        pen=(1-ss(.16,.42,d)) if lit else np.exp(-d/.10)*.55
        v=np.where(fl[...,None],floorfn*(np.maximum(pen,0)*.9+.07)[...,None]+w.fog*.12*ss(.5,2.5,d)[...,None],v)
        best=d.copy()
        for c0,c1 in w.cols:
            # front face d=0
            f=(s>c0)&(s<c1)
            if f.any():
                k=(masked(lambda *q:w.conc(*q,plain=True),f,s*1.7+.3+c0,h*1.3+.9,foot*1.5)*np.interp(s,w.tk,w.tv)*(1.0 if lit else .8)*(1-.35*ss(.12,PB,h)))
                v=np.where(f[...,None],(k[...,None]*tint),v); best=np.where(f,0,best)
            # side face s=c (the one turned to the camera)
            sc=c0 if c0>0 else c1
            ds=sc/np.where(np.abs(s)<1e-4,1e-4,s)-1; f=(ds>0)&(ds<.26)&(ds<best)
            hh=h*(1+ds); k=(.105 if lit else .016)*(1-.55*ss(.05,.26,ds))*(1-.4*ss(0,PB,hh))*np.clip(1+.12*noise(N1,ds,hh,1.5,.5,c0),.5,1.5)
            v=np.where(f[...,None],k[...,None]*tint,v); best=np.where(f,ds,best)
        out[u]=v[u]; return out,m|u

def dirs(W,H,r0,r1):
    th=((np.arange(W)+.5)/W-.5)*2*np.pi; el=(.5-(np.arange(r0,r1)+.5)/H)*np.pi; th,el=np.meshgrid(th.astype(np.float32),el.astype(np.float32))
    return np.cos(el)*np.sin(th),np.sin(el),np.cos(el)*np.cos(th),th,el
def skymask(px,py):
    wl=ss(3,-3,px-(322+.37*py)); wr=ss(-3,3,px-(1581-.3976*py)); roof=np.maximum(np.where(px<952,375+(px-568)*-.945,12+(px-952)*.871),0)
    b=ss(-5,0,py-roof)*(px>540)*(px<1330); return np.clip(np.maximum(np.maximum(wl,wr),b),0,1)     # 1 = solid
class Sky:
    KAZ,KEL=np.radians(-43),np.radians(58)
    def __init__(s,lin):
        yy,xx=np.mgrid[2:360:6,330:1560:8].astype(np.float32); ok=(skymask(xx,yy+12)<.01)&(skymask(xx-14,yy+5)<.01)&(skymask(xx+14,yy+5)<.01)
        xx,yy=xx[ok],yy[ok]; L=lum(lin[yy.astype(int),xx.astype(int)]); X=(xx-CX)/F; Y=(HZ-yy)/F; n=np.sqrt(1+X*X+Y*Y); s.p=None
        f=lambda p:np.log(s.haze(X/n,Y/n,1/n,p)+1e-3)-np.log(L+1e-3)
        r=least_squares(f,[-1,.40,.4,-4.5,.5],loss='soft_l1',bounds=([-4,.15,.3,-8,.1],[2.5,.8,.42,-3,.6])); s.p=r.x; print('sky fit',r.x.round(3),'rms log',np.sqrt((f(r.x)**2).mean()).round(3),'n',len(L))
    def loc(s,x,y,z):
        k=(np.cos(s.KEL)*np.sin(s.KAZ),np.sin(s.KEL),np.cos(s.KEL)*np.cos(s.KAZ)); e1=(np.cos(s.KAZ),0,-np.sin(s.KAZ)); e2=(-np.sin(s.KEL)*np.sin(s.KAZ),np.cos(s.KEL),-np.sin(s.KEL)*np.cos(s.KAZ))
        c=np.clip(x*k[0]+y*k[1]+z*k[2],-1,1); a=np.arccos(c); u=x*e1[0]+z*e1[2]; v=x*e2[0]+y*e2[1]+z*e2[2]; r=np.maximum(np.hypot(u,v),1e-6); return a,a*u/r,a*v/r
    def haze(s,x,y,z,p):
        a,u,v=s.loc(x,y,z); return np.exp(p[0]-(u/p[1])**2-(v/p[2])**2)+np.exp(p[3]-a/p[4])+.0022
    def __call__(s,x,y,z):
        a,u,v=s.loc(x,y,z); n=noise(N2,x/(1.1+np.abs(y)),z/(1.1+np.abs(y)),.5,.5)+.4*noise(N1,x/(1.1+np.abs(y)),z/(1.1+np.abs(y)),.9,.9)
        h=s.haze(x,y,z,s.p); h=h/(1+(h/.5)**4)**.25*(1+.09*n)
        sg=np.radians(1); core=62*np.exp(-.5*(a/(5.2*sg))**2)+11*np.exp(-a/(5.0*sg))      # veiled key
        core*=1+.10*n
        return (h[...,None]*A(1.,.995,.965)+core[...,None]*A(1.,.985,.95)).astype(np.float32)

class Floor:
    def __init__(s,img):
        n=900; g=(np.arange(n)+.5)/n*2-1; gx,gz=np.meshgrid(g,g); rr=np.hypot(gx,gz); e=-(1-rr)*np.pi/2; t=np.arctan2(gx,gz)
        x,y,z=np.cos(e)*np.sin(t),np.sin(e),np.cos(e)*np.cos(t); zz=np.maximum(z,1e-5); px,py=CX+F*x/zz,HZ-F*y/zz
        K=((z>.05)&(px>20)&(px<1772)&(py>790)&(py<1012)).astype(np.float32); P=np.minimum(samp(img,px,py),.6)*K[...,None]; num=0;den=0
        for sg,wt in ((7,1),(18,.05),(45,2e-3),(110,1e-4),(260,1e-6)): num=num+wt*cv2.GaussianBlur(P,(0,0),sg); den=den+wt*cv2.GaussianBlur(K,(0,0),sg)
        s.pol=(num/np.maximum(den,1e-12)[...,None]).astype(np.float32); s.n=n
    def __call__(s,x,y,z,th,el,W):
        rr=1+el/(np.pi/2); q=lambda v:((rr*v+1)/2*s.n-.5).astype(np.float32)
        pol=cv2.remap(s.pol,q(np.sin(th)),q(np.cos(th)),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); pol=.3*pol+.7*lum(pol)[...,None]*A(1,.985,.97)
        k=1/np.maximum(-y,2e-3); wx,wz=x*k,z*k; foot=np.maximum(wx*wx+wz*wz+1,1)*(2*np.pi/W); fd=lambda f:1/(1+(foot*f)**2)   # eye heights
        pL=-(wx*np.cos(WL.a)-wz*np.sin(WL.a))*EYE                 # 1 at left wall, negative away from it
        tgt=(.060+.13*ss(.75,-.9,pL))*(1-.35*ss(1.6,2.6,-wz*EYE)); dep=-np.degrees(el); az=np.abs(np.degrees(th))
        zf=np.maximum(z,1e-5); fx,fy=CX+F*x/zf,HZ-F*y/zf
        w=np.where(z>.05,np.maximum(ss(380,860,np.abs(fx-CX-40)),ss(780,1000,fy)),1.)[...,None]; T=tgt[...,None]*A(1,.985,.97)
        base=pol*(1-w)+T*w; s.gain=np.where((y<-.02)[...,None],1+w*ss(742,800,fy)[...,None]*(np.clip(lum(T)/np.maximum(lum(pol),1e-4),.7,4.)[...,None]-1),1)
        # joint grid measured from the rectified render
        ta,tb=np.tan(np.radians(-28.6)),np.tan(np.radians(24.6)); qa=wx-ta*(wz-2.376); qb=wx-tb*(wz-2.376)
        La=np.r_[-1.88-.74*np.arange(40,0,-1),-1.88,-1.16,-.44,.296,1.04,1.776,1.776+.74*np.arange(1,41)]
        Lb=np.r_[-1.36-.62*np.arange(40,0,-1),-1.36,-.70,-.10,.60,1.20,1.84,1.84+.62*np.arange(1,41)]
        wob=.0022*noise(N2,wx,wz,.22,.22,.4,.8)+.0008*noise(N1,wx,wz,.5,.5,.3,.3)+.016*noise(N2,wx,wz,.05,.05,.3,.3)
        def nr(v,L,c): i=np.searchsorted((L[1:]+L[:-1])/2,v); return np.abs(v-L[np.clip(i,0,len(L)-1)])*c
        da=nr(qa+wob,La,np.cos(np.arctan(ta))); db=nr(qb-wob,Lb,np.cos(np.arctan(tb))); ia,ib=np.searchsorted(La,qa+wob),np.searchsorted(Lb,qb-wob)
        h=np.sin(ia*127.1+ib*311.7)*43758.5; h=h-np.floor(h); h2=(h*57.3)%1
        t=1+(.34*(h-.5))*fd(1.5)
        t+=.10*noise(N2,wx,wz,.13,.13,.1)+.11*noise(N1,wx,wz,.37,.37,.3,.1)*fd(6)+.09*noise(N3,wx,wz,.9,.9,.7,.2)*fd(90)+.07*noise(N3,wx,wz,3.1,3.1,.2,.6)*fd(300)
        gr=noise(N1,wx,wz,.55,.55,.6,.4)+.55*noise(N3,wx,wz,.7,.7,.15,.35)+1.3*(h2-.55); t*=1-.50*ss(.75,2.3,gr)*fd(20)       # soot mottling, tile by tile
        e=np.minimum(da,db); t*=1-.22*np.exp(-e/.045)*fd(8)
        for q_ in (da,db):
            wd=.0085; ww=np.maximum(wd,foot*.7); t*=1-.86*np.minimum(wd/ww,1)*np.exp(-(q_/ww)**2); t*=1+.12*np.exp(-((q_-.022)/.007)**2)*fd(60)
        return base*np.maximum(t,.04)[...,None],wx,wz

def render(W,sup=1):
    global WL
    H=W//2; lin=load(); img=up(lin)
    m=lambda x0,x1,y0,y1:np.median(lin[y0:y1,x0:x1].reshape(-1,3),0)
    eL,eR=m(45,130,150,420),m(1690,1790,150,480); print('wall edge tone L/R',eL,eR)
    tL,tR=lum(eL),lum(eR); fx=lambda c:(c/lum(c)).astype(np.float32); tintL,tintR=fx(eL)*.5+.5,fx(eR)*.5+.5
    WL=Wall(VPL,-1,[9,8.1,7.3,6.7,6.15,5.6,5.27,4.76,4.47,4.17,3.8,3.63,3.42,3.08,2.72,2.31],np.array([.70,.745,1.115,1.475,1.585,1.92,2.28]),[(2.21,2.305),(.62,.72),(-.95,-.85)],
      ([-2.4,-1.6,0,1.2,2.3,4],[.085,.11,.125,.125,tL,tL*1.1]),lin,.045)
    WR=Wall(VPR,1,[9,8,7.15,6.4,5.77,5.5,5.08,4.72,4.25,3.67,3.40,3.16,2.80],np.array([.69,.74,1.13,1.175,1.52,1.56,1.92,2.30]),[(2.36,2.51),(.50,.65),(-1.36,-1.21)],
      ([-2.4,-1.6,0,1.5,2.85,4],[.13,.22,.31,.33,tR,tR*1.1]),lin,.006)
    sky=Sky(lin); fl=Floor(img)
    def comp(W,H,r0,r1):
        x,y,z,th,el=dirs(W,H,r0,r1); Z=np.maximum(z,1e-5); px,py=CX+F*x/Z,HZ-F*y/Z; fr=z>.05
        S=sky(x,y,z); E=S.copy(); isf=np.zeros(x.shape,bool)
        fc=np.zeros_like(S); fl.gain=1
        if r1>H//2-2: fc,wx,wz=fl(x,y,z,th,el,W); E=np.where((y<0)[...,None],fc,E)
        _,tl,_,_=WL.hit(x,y,z); _,tr,_,_=WR.hit(x,y,z)
        cl,ml=WL(x,y,z,W,tintL,fc); cr,mr=WR(x,y,z,W,tintR,fc)
        okl,okr=WL.hit(x,y,z)[0],WR.hit(x,y,z)[0]
        ml&=(tl<=tr)|~okr; mr&=(tr<tl)|~okl
        E=np.where(ml[...,None],cl,E); E=np.where(mr[...,None],cr,E)
        # contact darkening in the corner behind the camera
        gap=np.abs(1/np.maximum(tl,1e-3)-1/np.maximum(tr,1e-3))*np.minimum(tl,tr); E*=np.where(okl&okr&(z<0)&(ml|mr),1-.55*np.exp(-gap/.10)-.15*np.exp(-gap/.5),1)[...,None]
        # ---- projected render
        src=samp(img,px,py); dk=ss(.16,.03,lum(src))[...,None]*(py>665)[...,None]; src=(src*(1-dk)+lum(src)[...,None]*A(1,.985,.97)*dk)*fl.gain; sol=skymask(px,py); nb=noise(N1,th,el,1.3,1.3)
        b_s=ss(2,120,py)                                              # sky
        # walls & floor at frame sides, top and bottom; the roof apex stays fully render
        side=ss(4,95,px+9*nb)*ss(4,95,1788-px+9*nb); wallzone=(px<340+.37*py)|(px>1565-.4*py)
        top=np.where(wallzone,ss(3,70,py+6*nb),ss(0,3,py)); bot=ss(2,120,1020-py+14*nb)
        b=(sol*top+(1-sol)*b_s)*side*bot*fr
        b=np.where(py>600,side*bot*fr,b)
        return src*b[...,None]+E*(1-b[...,None])
    P=np.empty((H,W,3),np.float32); c=128; k=sup
    for r in range(0,H,c):
        q=comp(W*k,H*k,r*k,min(r+c,H)*k); P[r:r+c]=cv2.resize(q,(W,q.shape[0]//k),interpolation=cv2.INTER_AREA) if k>1 else q
    P=np.maximum(P,1e-5); return P


if __name__=='__main__':
    if len(sys.argv)<3: raise SystemExit('usage: hdri_converging_walls.py source.png OUTPUT_NAME [width [supersample]]')
    import json; from hdri_core import save
    W=int(sys.argv[3]) if len(sys.argv)>3 else 4096
    print(json.dumps(save(render(W,int(sys.argv[4]) if len(sys.argv)>4 else 2),sys.argv[2]),indent=2))
