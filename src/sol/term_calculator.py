import math as m

def calculate_term_1(v:float, b_z:float) -> float:
    return (m.pow(v,2)*max(0,-b_z))

def calculate_term_2(v:float, b_t:float, thetha:float) -> float: 
    return (m.pow(v,4)*m.pow(b_t,2)*m.sin(thetha))
