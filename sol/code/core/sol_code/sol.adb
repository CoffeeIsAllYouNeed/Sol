with Ada.Numerics;
with Ada.Numerics.Long_Elementary_Functions;
use Ada.Numerics.Long_Elementary_Functions;

package body Sol is
   function T1 (V, Bz : Long_Float) return Long_Float is
     (V * V * Long_Float'Max (-Bz, 0.0));

   function T2 (V, Bt, Th : Long_Float) return Long_Float is
     ((V * V * Bt * Sin (Th * Ada.Numerics.Pi / 180.0)) ** 2);

   procedure Fit (M : in out Model; V, Bz, Bt, Th : Vec) is
   begin
      M.S1_Max := 0.0;
      M.S2_Max := 0.0;
      for K in V'Range loop
         M.S1_Max := Long_Float'Max (M.S1_Max, T1 (V (K), Bz (K)));
         M.S2_Max := Long_Float'Max (M.S2_Max, T2 (V (K), Bt (K), Th (K)));
      end loop;
      if M.S1_Max <= 0.0 then
         M.S1_Max := 1.0;
      end if;
      if M.S2_Max <= 0.0 then
         M.S2_Max := 1.0;
      end if;
   end Fit;

   procedure Predict (M : Model; V, Bz, Bt, Th : Vec; Storms : out Int_Vec; D : out Vec) is
      A    : constant Long_Float := Exp (-1.0 / M.Tau);
      Prev : Long_Float := 0.0;
   begin
      for K in V'Range loop
         D (K) := M.I1 * T1 (V (K), Bz (K)) / M.S1_Max + M.I2 * T2 (V (K), Bt (K), Th (K)) / M.S2_Max + A * Prev;
         Prev := D (K);
         Storms (K) := (if D (K) >= M.D_Th then 1 else 0);
      end loop;
   end Predict;
end Sol;
