"""Independent numerical review: augmented weighted least squares, no producer imports."""
import numpy as np

def design(train, test, method, role_fields):
    def base(rows):
        d=np.log([r['D'] for r in rows]); p=np.array([r['p']/r['D'] for r in rows]); n=np.log([r['rpm'] for r in rows])
        return np.array([d,p,[r['blades'] for r in rows],n,d*d,p*p,n*n,d*p,p*n]).T
    x,z=base(train),base(test)
    if method=='B0': return x,z
    brands=sorted({r['brand'] for r in train})
    def brands_matrix(rows): return np.array([[r['brand']==b for b in brands] for r in rows],float)
    x=np.column_stack([x,brands_matrix(train)]); z=np.column_stack([z,brands_matrix(test)])
    unique={r['id']:r for r in train}
    cx=[];cz=[]
    for role in role_fields:
        cats=sorted({(r['brand'],r[role]) for r in unique.values() if r.get(role)})
        def contrasts(rows):
            mat=np.zeros((len(rows),len(cats)))
            for j,(brand,cat) in enumerate(cats):
                known=[r for r in unique.values() if r['brand']==brand and r.get(role)]
                freq=sum(r[role]==cat for r in known)/len(known)
                seen={r[role] for r in known}
                for i,r in enumerate(rows):
                    if r['brand']==brand and r.get(role) in seen: mat[i,j]=(r[role]==cat)-freq
            return mat
        cx.append(contrasts(train));cz.append(contrasts(test))
    if cx:
        a=np.column_stack(cx); b=np.column_stack(cz)
        x=np.column_stack([x,a]);z=np.column_stack([z,b])
        if method=='INT':
            for f in ('D','ratio'):
                aa=np.log([r['D'] for r in train]) if f=='D' else np.array([r['p']/r['D'] for r in train])
                bb=np.log([r['D'] for r in test]) if f=='D' else np.array([r['p']/r['D'] for r in test])
                x=np.column_stack([x,a*aa[:,None]]);z=np.column_stack([z,b*bb[:,None]])
    if method in ('P','ALLP'):
        x=np.column_stack([x,[r['photo'] for r in train]]);z=np.column_stack([z,[r['photo'] for r in test]])
    return x,z

def solve(train,test,target,alpha,matrices):
    x,z=matrices
    ids={r['id'] for r in train};counts={k:sum(r['id']==k for r in train) for k in ids}
    w=np.array([1/(len(ids)*counts[r['id']]) for r in train])
    mu=np.average(x,axis=0,weights=w);sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=w))
    const=np.ptp(x,axis=0)<1e-12;sd[const]=1
    x=(x-mu)/sd;z=(z-mu)/sd;x[:,const]=0;z[:,const]=0
    x=np.column_stack([np.ones(len(x)),x]);z=np.column_stack([np.ones(len(z)),z])
    reg=np.sqrt(alpha)*np.eye(x.shape[1]);reg[0,0]=0
    aug=np.row_stack([x*np.sqrt(w)[:,None],reg])
    y=np.log([r[target] for r in train]);rhs=np.r_[y*np.sqrt(w),np.zeros(x.shape[1])]
    coef=np.linalg.lstsq(aug,rhs,rcond=None)[0]
    return np.exp(z@coef)

def legacy_matrices(train,test,method):
    def build(rows):
        d=np.log([r['D'] for r in rows]);p=np.array([r['p']/r['D'] for r in rows]);n=np.log([r['rpm'] for r in rows])
        a=[d,p,[r['blades'] for r in rows],n,d*d,p*p,n*n,d*p,p*n]
        if method!='B0':a.append([1 if r['brand']=='APC' else -1 for r in rows])
        if method=='B2':
            a.extend([[{'Thin Electric':1,'Sport':-1}.get(r['line'],0) for r in rows],[{'GF Series':1,'Scimitar Series':-1}.get(r['line'],0) for r in rows]])
        return np.array(a,float).T
    return build(train),build(test)
