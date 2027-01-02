"""Close a perspective render of a courtyard with parallel side walls into a 360 HDR environment.

The side walls continue by folding their own panels. The rear is the front turned 180 degrees.

Worked example. Constants marked as measured belong to one render. Copy the file and re-measure them for another.
"""
import cv2,numpy as np,sys
cv2.setNumThreads(2)
SRC=sys.argv[1] if len(sys.argv)>1 else ''
F,CX,CY=896.,913.,700.                       # 90 deg hFOV, level horizon at y=700
L28,L119,L264,R=885.,794.,649.,807.           # pilaster / fold columns, as offset from CX
HB,HT=33.5/888, 625.5/888                     # camera height, side wall height
SS=3
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
lum=lambda c:c@np.array([.2126,.7152,.0722],np.float32)

# ---------- source -> linear HDR ----------
def load():
    s=cv2.cvtColor(cv2.imread(SRC),cv2.COLOR_BGR2RGB).astype(np.float32)/255
    h,w=s.shape[:2]
    # soft deband of smooth dark gradients (8-bit source)
    sm=cv2.bilateralFilter(s,9,.018,4); s=np.where((np.abs(sm-s).max(2)<.012)[...,None],sm,s)
    lin=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4).astype(np.float32)
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    v=cv2.GaussianBlur(s.min(2),(0,0),.8)
    # neutralise chromatic fringes round the strips
    br=ss(.35,.7,s.max(2))*(yy<738); tint=np.array([.95,1.,.965],np.float32)
    lin=lin*(1-.85*br[...,None])+.85*br[...,None]*lum(lin)[...,None]*tint
    k=ss(.80,.99,v)**1.6
    gain=np.zeros((h,w),np.float32)
    side=(np.abs(xx-192)<16)|(np.abs(xx-1638)<18); side&=(yy>150)&(yy<722)
    gain[:]=14
    gain[(yy>150)&(yy<182)&(xx>480)&(xx<1345)]=70       # hero wall top strip
    gain[(yy>700)&(yy<738)]=38                            # floor-line strips
    gain[side]=60                                       # vertical strips
    gain[((np.abs(xx-423)<20)|(np.abs(xx-1399)<20))&(yy>440)&(yy<680)]=45
    gain[yy>738]=3
    gain=cv2.GaussianBlur(gain,(0,0),1.5)
    lin=lin*(1+gain*k)[...,None]
    return lin
def up(lin):   # upscale in log space: no ringing around hot pixels
    l=np.log(lin+2e-3); h,w=l.shape[:2]
    l=cv2.resize(l,(w*SS,h*SS),interpolation=cv2.INTER_CUBIC)
    # recover edge acuity lost to upsampling
    l+=.22*(l-cv2.GaussianBlur(l,(0,0),SS*.8))
    return np.maximum(np.exp(l)-2e-3,0).astype(np.float32)
def samp(img,x,y,s=SS):
    return cv2.remap(img,((x+.5)*s-.5).astype(np.float32),((y+.5)*s-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

# ---------- side wall extension: z -> source column ----------
def fold(seq,z0):
    zz=[F/a for a in seq]; d=np.abs(np.diff(zz)); t=np.concatenate([[0],np.cumsum(d)]); t*=z0/t[-1]
    return z0-t, np.array(zz)       # world z knots (descending), source z knots
SL=[L28,L119,L264,L119,L28,L119,L28]
KL=fold(SL,F/L28); KR=fold([L119]+SL,F/R)
def wall_ext(img,z,y,right):
    kw,ks=KR if right else KL
    zs=np.interp(z,kw[::-1],ks[::-1]); rel=F/zs; px=CX-rel
    top=57+.698*px; base=735-.0155*px*1.35
    v=(HT-y)/(HT+HB); py=top+v*(base-top)
    return samp(img,px,py)

# ---------- noise ----------
rng=np.random.default_rng(1977)
def tile(n,lo,hi):
    f=np.fft.rfft2(rng.standard_normal((n,n))); ky=np.fft.fftfreq(n)[:,None]*n; kx=np.fft.rfftfreq(n)[None]*n
    k=np.hypot(kx,ky); f*=np.where((k>=lo)&(k<=hi),1/np.maximum(k,1)**1.0,0); t=np.fft.irfft2(f,s=(n,n)); return (t/t.std()).astype(np.float32)
N1,N2,N3=tile(1024,2,500),tile(1024,2,60),tile(1024,16,500)
def noise(t,x,z,scale,ax=0.,az=0.):
    n=t.shape[0]; return cv2.remap(t,((x*scale+ax)%1*n).astype(np.float32),((z*scale+az)%1*n).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)

def dirs(W,H,r0,r1):
    u=(np.arange(W,dtype=np.float32)+.5)/W; v=(np.arange(r0,r1,dtype=np.float32)+.5)/H
    th=(u-.5)*2*np.pi; el=(.5-v)*np.pi; th,el=np.meshgrid(th,el)
    x=np.cos(el)*np.sin(th); y=np.sin(el); z=np.cos(el)*np.cos(th)
    s=np.where(z>=0,1,-1).astype(np.float32); return x*s,y,np.maximum(z*s,1e-5),s,th,el

# ---------- upper hemisphere (walls + sky) ----------
def upper(img,x,y,z,s,el,skyfill):
    px=CX+F*x/z; py=CY-F*y/z
    ax=np.maximum(np.abs(x),1e-6); wz=z/ax; wy=y/ax           # hit on |x|=1 wall
    right=x>0
    inside=np.where(right,ss(-3,3,R-(px-CX)),ss(-3,3,L28-(CX-px)))
    src=samp(img,px,py)
    ext=np.zeros_like(src)
    for r in (False,True):
        m=(right==r)&(inside<1)&(wy<HT+.02)
        if m.any(): ext=np.where(m[...,None],wall_ext(img,np.minimum(wz,2),np.clip(wy,-.1,HT+.05),r),ext)
    skyc=skyfill(x*s,y,z*s)
    top_el=np.arctan2(HT*ax,np.hypot(ax,z))
    topline=ss(-.002,.002,wy-(HT+.004))                     # anti-aliased coping edge
    ext=ext*(1-topline[...,None])+skyc*topline[...,None]
    # in the source frame: real sky until near the top border, then fill
    # feather only where the pixel is sky (above the local roof line)
    roof=np.where(px<308,57+.698*px,np.where(px>1518,272-.708*(px-1518),np.where((px<396)|(px>1428),272,118)))
    wall=ss(-7,-2,py-roof)
    fe=ss(4,112,py)*ss(8,300,px)*ss(8,300,1784-px); fe=np.maximum(fe,wall)
    src_s=src*fe[...,None]+skyc*(1-fe[...,None])
    return src_s*inside[...,None]+ext*(1-inside[...,None]), 

# ---------- sky ----------
class Sky:
    def __init__(s,lin):
        g=lambda x0,x1,y0,y1:np.median(lin[y0:y1,x0:x1].reshape(-1,3),0)
        s.hi=g(0,120,0,8); s.mid=g(600,1200,0,10); s.hi=.55*s.hi+.45*s.mid*.8; print('sky corner',s.hi,'centre',s.mid)
        n=5200; v=rng.standard_normal((n,3)); v/=np.linalg.norm(v,axis=1)[:,None]; v=v[v[:,1]>.3]; s.v=v
        s.I=np.minimum(.02*rng.pareto(1.5,len(v))+.02,1.2); s.c=rng.uniform(-1,1,len(v))
    def __call__(s,x,y,z):
        el=np.arcsin(np.clip(y,-1,1)); az=np.abs(np.arctan2(x,np.abs(z)))     # 0 = hero/rear wall, pi/2 = sides
        # glow: strong above hero walls, weak above side walls
        g=np.exp(-np.maximum(el-np.radians(36),0)/.22)*(np.exp(-(az/.55)**2))
        c=s.hi*(.82+.18*np.cos(el))[...,None]+(s.mid-s.hi)*g[...,None]
        g2=np.exp(-np.maximum(el-np.arctan(HT*np.maximum(np.sin(az),.3)),0)/.10)*ss(.5,1.1,az)
        c=c+np.array([.006,.0075,.0075])*g2[...,None]
        n=noise(N2,x/(1.2+y),z/(1.2+y),.35); return (c*(1+.06*n)[...,None]).astype(np.float32)
    def stars(s,img,W,H):
        r=W/8192*1.15
        for (x,y,z),I,c in zip(s.v,s.I,s.c):
            el=np.arcsin(y); th=np.arctan2(x,z); px=(th/2/np.pi+.5)*W-.5; py=(.5-el/np.pi)*H-.5
            ce=np.cos(el); rx=r/max(ce,.02)
            X=np.arange(int(px-3*rx),int(px+3*rx)+2); Y=np.arange(max(int(py-3*r),0),min(int(py+3*r)+2,H))
            g=np.exp(-.5*((Y[:,None]-py)/r)**2-.5*((X[None]-px)/rx)**2)
            # only on clear sky
            if img[min(max(int(round(py)),0),H-1),int(px)%W].max()>.05: continue
            a=abs(z); ok=True
            if a>0:
                qx=CX+F*(x*np.sign(z))/a; qy=CY-F*y/a
                if -5<qx<1797 and qy>6: ok=False               # source already has its own stars there
            if not ok: continue
            img[np.ix_(Y,X%W)]+=(I*g)[...,None]*np.array([1+.12*c,1,1-.12*c],np.float32)
        return img

# ---------- floor ----------
class Floor:
    def __init__(s,img,low):
        """low = low-res pano of the upper hemisphere + projected source floor (HDR), used for glossy reflection and tone."""
        H,W=low.shape[:2]; s.W,s.H=W,H
        # planar reflection with parallax: mirror about the wall base, not the horizon
        vv=(np.arange(H,dtype=np.float32)+.5)/H; uu=(np.arange(W,dtype=np.float32)+.5)/W
        thg,elg=np.meshgrid((uu-.5)*2*np.pi,(.5-vv)*np.pi)
        HD=np.minimum(np.maximum(HB*np.abs(np.sin(thg)),0)+1e-4,33.5/888)
        HD=np.maximum(HD,(33./F)*np.abs(np.cos(thg)))               # camera height / wall distance
        eu=np.arctan(np.tan(np.clip(-elg,1e-4,1.55))-2*HD)
        mir=cv2.remap(low,((thg/2/np.pi+.5)*W-.5).astype(np.float32),((.5-eu/np.pi)*H-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        mir[(elg>=0)|(np.tan(-elg)<HD)]=0
        # roughness: long vertical smear, narrow horizontal one
        pad=W//8; m=np.hstack([mir[:,-pad:],mir,mir[:,:pad]])
        deg=W/360
        m=.5*cv2.GaussianBlur(m,(0,0),sigmaX=.35*deg,sigmaY=.9*deg)+.35*cv2.GaussianBlur(m,(0,0),sigmaX=.9*deg,sigmaY=5*deg)+.35*cv2.GaussianBlur(m,(0,0),sigmaX=2.5*deg,sigmaY=11*deg)+.15*cv2.GaussianBlur(m,(0,0),sigmaX=7*deg,sigmaY=16*deg)
        s.refl=m[:,pad:-pad]
        x,y,z,sg,th,el=dirs(W,H,0,H)
        px=CX+F*x/z; py=CY-F*y/z
        ok=(px>20)&(px<1772)&(py>752)&(py<1008)
        M=np.full((H,3),np.nan); Rf=np.full((H,3),np.nan)
        for r in range(H//2,H):
            k=ok[r]&(np.abs(px[r]-CX)>420)                        # flanks: what the extension borders on
            if k.sum()>8: M[r]=np.median(low[r][k],0); Rf[r]=s.refl[r][k].mean(0)
        good=np.where(np.isfinite(M[:,0]))[0]; a,b=good[0],good[-1]
        M[H//2:a]=M[a]; Rf[H//2:a]=Rf[a]
        for r in range(b+1,H): M[r]=M[b]; Rf[r]=Rf[b]
        M[:H//2]=M[H//2]; Rf[:H//2]=Rf[H//2]
        s.M=cv2.GaussianBlur(M.astype(np.float32),(1,0),sigmaX=.01,sigmaY=1.2*deg) if False else M.astype(np.float32)
        kern=np.exp(-.5*(np.arange(-12,13)/4.)**2); kern/=kern.sum()
        pd=lambda q:np.stack([np.convolve(np.pad(q[:,i],12,'edge'),kern,'valid') for i in range(3)],1).astype(np.float32)
        s.M=pd(s.M); s.R=pd(Rf)
        print('floor tone near/far',s.M[a],s.M[b],'elev',90-180*a/H,90-180*b/H)
        # low-frequency colour field around the nadir: normalised convolution of source floor in polar space
        n=768; g=(np.arange(n)+.5)/n*2-1; gx,gz=np.meshgrid(g,g); rr=np.hypot(gx,gz); e=-(1-rr)*np.pi/2   # r=0 nadir, r=1 horizon
        t=np.arctan2(gx,gz); mx=((t/2/np.pi+.5)*W-.5).astype(np.float32); my=((.5-e/np.pi)*H-.5).astype(np.float32)
        P=cv2.remap(low,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP); K=cv2.remap(ok.astype(np.float32),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP); K=(K>.99)&(rr<.97)
        P=np.minimum(P,.6); K=K.astype(np.float32); num=np.zeros_like(P); den=np.zeros_like(K)
        for sig,wt in ((6,1),(16,.05),(40,2e-3),(95,1e-4),(220,1e-6)):
            num+=wt*cv2.GaussianBlur(P*K[...,None],(0,0),sig); den+=wt*cv2.GaussianBlur(K,(0,0),sig)
        s.polar=(num/np.maximum(den,1e-12)[...,None]).astype(np.float32); s.n=n
    def low(s,th,el):
        rr=1+el/(np.pi/2); x=(rr*np.sin(th)+1)/2*s.n-.5; y=(rr*np.cos(th)+1)/2*s.n-.5
        pol=cv2.remap(s.polar,x.astype(np.float32),y.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        mx=((th/2/np.pi+.5)*s.W-.5).astype(np.float32); my=((.5-el/np.pi)*s.H-.5).astype(np.float32)
        rf=cv2.remap(s.refl,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        my0=np.clip(my,0,s.H-1); i=my0.astype(int)
        ratio=np.clip(lum(rf)/np.maximum(lum(s.R[i]),1e-6),.35,14)
        dep=-np.degrees(el); ratio=np.where(ratio>1,1+(ratio-1)*(1-ss(3.5,15,dep)),ratio)      # streaks die out like the render's
        prof=s.M[i]*(.45+.55*np.minimum(ratio,1))[...,None]
        prof=prof+(.6*lum(s.M[i])*np.maximum(ratio-1,0))[...,None]*np.array([.97,1.,.97],np.float32)   # neutral streaks
        dep=-np.degrees(el); w=ss(9,24,dep)[...,None]
        pol=pol*(1-.72*ss(22,62,dep))[...,None]                     # sky-lit only underfoot: fall off to dark concrete
        g=lum(pol)[...,None]; pol=pol*.55+.45*g*np.array([1.,.985,.985],np.float32)
        return prof*(1-w)+pol*w
    def __call__(s,img,x,y,z,sg,th,el,W):
        px=CX+F*x/z; py=CY-F*y/z
        src=samp(img,px,py)
        k=HB/np.maximum(-y,1e-4); wx=x*sg*k/HB; wz=z*sg*k/HB        # floor position in camera heights
        base=s.low(th,el); d=np.hypot(wx,wz)
        foot=np.maximum(d*d+1,1)*(2*np.pi/W)                       # pixel footprint -> LOD fade
        fd=lambda f:1/(1+(foot*f*1.2)**2)
        tex=1+.10*noise(N2,wx,wz,.11)*fd(3)+.085*noise(N1,wx,wz,.31,.3,.1)*fd(12)+.075*noise(N3,wx,wz,1.3,.7,.2)*fd(200)+.05*noise(N3,wx,wz,5.1,.2,.6)*fd(900)
        # damp / worn patches elongated across the view, as in the render
        st=noise(N2,wx*.55,wz*1.5,.07,.15,.4)+.45*noise(N2,wx*.6,wz*1.6,.23,.5,.9); tex*=1-.34*ss(.7,2.3,st)*fd(6)
        tex*=1+.18*ss(1.2,2.2,-st)*fd(6)
        # slab joints; front joints continue the render's own (vanishing at x=967), rear is the 180 deg twin
        seam=np.zeros_like(wx); edge=np.zeros_like(wx)
        def joint(dist,wid,a=1.):
            nonlocal seam,edge
            wob=.003*noise(N1,wx,wz,.9,.4,.8)
            q=np.abs(dist+wob); w_=np.maximum(wid,foot*.75); f=np.minimum(wid/w_,1)
            seam=np.maximum(seam,a*f*np.exp(-(q/w_)**2)); edge=np.maximum(edge,a*f*np.exp(-((q-2.2*w_)/w_)**2))
        fx=(wx-54/F*wz); 
        sx=wx*sg; szz=wz*sg; fx=sx-54/F*szz
        outer=szz>1.25; 
        d1=np.full_like(wx,9.); 
        for x0 in (-6.9,-5.2,-3.9,-2.5,-1.17,.193,1.11,2.45,3.8,5.1,6.8): d1=np.minimum(d1,np.abs(fx-x0))
        d1=np.where(outer,d1,9.); joint(d1,.011)
        d2=np.minimum(np.abs(szz-1.25),np.abs(szz-3.3)); joint(d2,.011)
        col=np.floor((fx+9)/1.33).astype(int); off=np.array([0,.55,-.3,.8,.2,-.5,.4,-.1,.65,.1,-.4,.3,.0,.5])[np.clip(col,0,13)]
        joint(np.where(outer,np.abs(szz-2.25-off*.55),9.),.008,.8)
        # centre band: large slabs across the nadir
        d3=np.full_like(wx,9.)
        for x0 in (-5.6,-3.6,-1.75,1.75,3.6,5.6): d3=np.minimum(d3,np.abs(wx-x0))
        joint(np.where(outer,9.,d3),.011)
        tone=.10*np.sin(np.floor((fx+9)/1.33)*12.9+sg*3)*np.where(outer,1,.3)
        tex*=(1+tone*fd(4))
        # drain grates, same type as in the render
        for gx,gz,w2,h2 in ((2.65,.45,.42,.24),(-2.7,-.35,.42,.24),(-.55,1.75,.30,.17),(.75,-1.9,.30,.17)):
            lx,lz=wx-gx,wz-gz; ins=ss(0,1,(w2-np.abs(lx))/np.maximum(foot,.006)+.5)*ss(0,1,(h2-np.abs(lz))/np.maximum(foot,.006)+.5)
            bars=.5+.5*np.cos(lx/w2*np.pi*14); bars=ss(.35,.65,bars)*fd(8)+(1-fd(8))*.5
            tex=tex*(1-ins)+ins*(.16+.75*bars)
        tex*=(1-.72*seam)*(1+.22*edge*(1-seam))
        ext=base*np.maximum(tex,.05)[...,None]
        # feather render -> extension, broken up by noise so no straight edge shows
        nb=noise(N1,wx,wz,.23,.1,.7)
        b=ss(0,1,(1012-py+12*nb)/110)*ss(0,1,(px-12+10*nb)/150)*ss(0,1,(1780-px+10*nb)/150)
        return src*b[...,None]+ext*(1-b[...,None])

def render(W):
    H=W//2; lin=load(); img=up(lin); sky=Sky(lin)
    def comp(W,H,r0,r1,floor=None):
        x,y,z,sg,th,el=dirs(W,H,r0,r1)
        U,=upper(img,x,y,z,sg,el,sky)
        px=CX+F*x/z
        ax=np.maximum(np.abs(x),1e-6); wy=y/ax; py=CY-F*y/z
        # wall/floor boundary: source frame uses the render itself (base ~y 738); outside, the wall base
        infl=np.where(x>0,(px-CX)<R,(CX-px)<L28)
        fl=np.where(infl,ss(738,746,py),ss(-.0006,.0006,-HB-wy)*(y<0))
        D=samp(img,px,py) if floor is None else floor(img,x,y,z,sg,th,el,W)
        return U*(1-fl[...,None])+D*fl[...,None]
    lw=2048; low=comp(lw,lw//2,0,lw//2)
    fo=Floor(img,low)
    P=np.empty((H,W,3),np.float32); c=256
    for r in range(0,H,c): P[r:r+c]=comp(W,H,r,min(r+c,H),fo)
    P=sky.stars(P,W,H)
    P=np.maximum(P,1e-5); return P


if __name__=='__main__':
    if len(sys.argv)<3: raise SystemExit('usage: hdri_parallel_walls.py source.png OUTPUT_NAME [width]')
    import json; from hdri_core import save
    W=int(sys.argv[3]) if len(sys.argv)>3 else 4096
    print(json.dumps(save(render(W),sys.argv[2]),indent=2))
