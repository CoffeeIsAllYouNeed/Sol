package Sol is
   type Vec is array (Positive range <>) of Long_Float;
   type Int_Vec is array (Positive range <>) of Integer;
   type Model is record
      I1, I2, Tau, D_Th : Long_Float := 0.0;
      S1_Max, S2_Max    : Long_Float := 1.0;
   end record;
   procedure Fit (M : in out Model; V, Bz, Bt, Th : Vec);
   procedure Predict (M : Model; V, Bz, Bt, Th : Vec; Storms : out Int_Vec; D : out Vec);
end Sol;
