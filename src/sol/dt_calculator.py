import math as m 

def calculate_dt(v:float, b_z:float, b_t: float, thetha: float, prev_dt: float,
                 i1: float, i2: float, nf1: float, nf2: float, tau: float, 
            ) -> float: 
    return (((i1*calculate_term_1(v,b_z))/nf1)
            + ((i2*calculate_term_2(v,b_t,thetha))/nf2)
            + (m.exp(-1/tau)*prev_dt)
        )


