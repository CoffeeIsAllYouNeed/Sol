import math as m

def calculate_disturbance_magnitude(
        i1: float, 
        i2: float,
        s1: float, 
        s2: float, 
        tau: float, 
        v: float,
        b_z: float, 
        b_t: float, 
        thetha: float, 
        prev_d: float
    ) -> float: 

    return ((i1*m.pow(v,2)*max(0,-b_z))/s1) + ((i2*m.pow(v,4)*m.pow(b_t,2)*m.sin(thetha))/s2) + (m.exp(-1/tau)*prev_d))
    

