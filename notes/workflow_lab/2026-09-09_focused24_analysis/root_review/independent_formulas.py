"""Independent algebra checks; no dataset or target reads. Dimensions same unit."""
import math
NOMINAL = dict(A=5., eps=.85, lam=.75, zeta=.5, e=.83, cfd=.015, alpha0=0., K0=6.11)

def l225_model_b(D, p):
    if D <= 0 or p < 0: raise ValueError('Require positive D and nonnegative pitch')
    beta = p / (D / 2)
    return {'ct': (-.034 * beta + .13306) * beta - .00287,
            'cq': ((.017716 * beta + .0064) * beta + .014084) / math.tau}

def p181(D, p, B=2, **overrides):
    """Appendix A lift/drag intermediate quantities instead of expanded Eq6/7."""
    c = NOMINAL | overrides
    if D <= 0 or p < 0 or B <= 0: raise ValueError('Invalid geometry')
    a = c['eps'] * math.atan2(p, math.pi * D) - c['alpha0']
    cl = c['K0'] * a / (1 + c['K0'] / (math.pi * c['A']))
    cd = c['cfd'] + cl * cl / (math.pi * c['A'] * c['e'])
    # Unit-normalized D=1, n=1, rho=1; source Eq49/50/52.
    blade_area = B * c['lam'] / (2 * c['A'])
    velocity_squared = (math.pi * c['zeta']) ** 2
    return {'ct': .5 * cl * blade_area * velocity_squared,
            'cq': .25 * B * cd * velocity_squared * blade_area}

if __name__ == '__main__':
    import ast, json
    from pathlib import Path
    root = Path('notes/workflow_lab')
    # Extract only pure formula functions. No loaders/import side effects.
    def extract(path, names):
        tree = ast.parse(path.read_text())
        body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        ns = {'math': math}
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), ns)
        return ns
    g21 = extract(root/'2026-08-23_G21_flyeval_baseline/g21lib.py', {'p181_ct','p181_cd','p181_cm'})
    g14 = extract(root/'2026-08-23_G14_replicate_L226_L225/g14lib.py', {'l225_beta','l225_ct0','l225_cp0'})
    inputs = [(8,4,2),(10,4.5,2),(12,6,2),(5,4.5,3),(9,6,4),(18,12,2)]
    records = []
    for D,p,B in inputs:
        a = l225_model_b(D,p); beta = g14['l225_beta'](D,p)
        b = {'ct':g14['l225_ct0'](beta),'cq':g14['l225_cp0'](beta)/math.tau}
        c = p181(D,p,B)
        d = {'ct':g21['p181_ct'](D,p,B,**NOMINAL),'cq':g21['p181_cm'](D,p,B,**NOMINAL)}
        errors = [abs(a[k]-b[k]) for k in a] + [abs(c[k]-d[k]) for k in c]
        assert max(errors) < 1e-12
        assert all(math.isclose(c[k], p181(D*.0254,p*.0254,B)[k],abs_tol=1e-12) for k in c)
        assert all(math.isclose(a[k], l225_model_b(D*.0254,p*.0254)[k],abs_tol=1e-12) for k in a)
        records.append(dict(D=D,p=p,B=B,l225=a,p181=c,max_abs_difference=max(errors)))
    Path(__file__).with_name('checks.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps({'status':'PASS','cases':len(records),'coefficient_checks':4*len(records), 'max_abs_difference':max(r['max_abs_difference'] for r in records)}))
