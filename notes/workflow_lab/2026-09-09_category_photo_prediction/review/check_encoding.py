import json
from pathlib import Path
import numpy as np
from independent_math import design
p=Path(__file__).resolve().parent
rows=[dict(id=str(i),brand='A',D=8+i,p=4,blades=2,rpm=5000,CT=.1,CQ=.01,line=['x','x','y'][i],photo=.1) for i in range(3)]
z=[dict(rows[0],id='test',line='unseen')]
x,t=design(rows,z,'B2M',['line']);assert np.allclose(x[:,-2:].mean(0),0);assert not t[:,-2:].any()
x2,t2=design(rows[:2],z,'B2M',['line']);assert not x2[:,-1].any() and not t2[:,-1].any()
# Duplicating RPM rows of one identity must not change per-model category frequencies.
x3,t3=design(rows+[dict(rows[0],rpm=6000)],z,'B2M',['line']);assert np.allclose(x[:,-2:],x3[:3,-2:])
out={'status':'PASS','checks':['Training centered contrasts have zero model-weighted mean','Unseen held-out category is zero before scaling','Single known training category produces only constant zero role column','Extra RPM row does not change category frequencies']}
(p/'ENCODING_REVIEW.json').write_text(json.dumps(out,indent=2)+'\n')
