pub struct Sol {
    pub i1: f64,
    pub i2: f64,
    pub tau: f64,
    pub d_th: f64,
    s: (f64, f64),
}

fn terms(v: f64, bz: f64, bt: f64, th: f64) -> (f64, f64) {
    (
        v * v * (-bz).max(0.0),
        (v * v * bt * th.to_radians().sin()).powi(2),
    )
}

impl Sol {
    pub fn new(i1: f64, i2: f64, tau: f64, d_th: f64) -> Self {
        Sol {
            i1,
            i2,
            tau,
            d_th,
            s: (1.0, 1.0),
        }
    }

    pub fn fit(mut self, v: &[f64], bz: &[f64], bt: &[f64], th: &[f64]) -> Self {
        self.s = (0..v.len())
            .map(|k| terms(v[k], bz[k], bt[k], th[k]))
            .fold((0.0, 0.0), |m, t| (m.0.max(t.0), m.1.max(t.1)));
        self.s = (
            if self.s.0 > 0.0 { self.s.0 } else { 1.0 },
            if self.s.1 > 0.0 { self.s.1 } else { 1.0 },
        );
        self
    }

    pub fn predict(&self, v: &[f64], bz: &[f64], bt: &[f64], th: &[f64]) -> (Vec<u8>, Vec<f64>) {
        let mut d = 0.0;
        let d: Vec<f64> = (0..v.len())
            .map(|k| {
                let t = terms(v[k], bz[k], bt[k], th[k]);
                d = self.i1 * t.0 / self.s.0
                    + self.i2 * t.1 / self.s.1
                    + (-1.0 / self.tau).exp() * d;
                d
            })
            .collect();
        (d.iter().map(|&x| (x >= self.d_th) as u8).collect(), d)
    }
}
