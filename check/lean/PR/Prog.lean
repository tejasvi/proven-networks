import PR.Tree

/-! # Programs, what "agrees with the network" means, and the statements proved for each network -/

open MeasureTheory

namespace PR

/-- a program: nested `if e ≤ f then .. else ..` with results of type `R` at the ends -/
inductive Pr (R : Type)
  | ret (r : R)
  | ite (e f : Ex) (p q : Pr R)

open Classical in
/-- run a program on the inputs `v` -/
noncomputable def Pr.run {R : Type} (v : List ℝ) : Pr R → R
  | ret r => r
  | ite e f p q => if e.eval v ≤ f.eval v then p.run v else q.run v

/-- `k` is the index of an entry of `y`, and this entry is strictly larger than all others. -/
def Picks (y : List ℝ) (k : ℕ) : Prop := k < y.length ∧ ∀ j < y.length, j ≠ k → y.getD j 0 < y.getD k 0

/-- `Picks y k` as a claim; the outputs are the variables `d, d+1, ...` -/
def pickClaim (d k : ℕ) : ℕ → Cl
  | 0 => Cl.tt
  | m + 1 => if m = k then pickClaim d k m else Cl.and (Cl.lt (Ex.var (d + m)) (Ex.var (d + k))) (pickClaim d k m)

/-- claim "the network picks what the program returns" for `m` outputs -/
def Pr.labels (d m : ℕ) : Pr ℕ → Cl
  | ret k => pickClaim d k m
  | ite e f p q => Cl.ite e f (p.labels d m) (q.labels d m)

/-- the largest answer a program can return -/
def Pr.maxLabel : Pr ℕ → ℕ
  | ret k => k
  | ite _ _ p q => Nat.max p.maxLabel q.maxLabel

theorem Pr.run_le (v : List ℝ) : ∀ p : Pr ℕ, p.run v ≤ p.maxLabel
  | .ret _ => le_rfl
  | .ite e f p q => by
      unfold Pr.run
      by_cases hc : e.eval v ≤ f.eval v
      · rw [ite_eq_left hc]; exact (run_le v p).trans (Nat.le_max_left _ _)
      · rw [ite_eq_right hc]; exact (run_le v q).trans (Nat.le_max_right _ _)

/-- the number `y` clipped to `[lo, hi]`, `lo = ± ln/lm` and so on -/
def clipEx (lo hi : Ex) (y : Ex) : Ex := Ex.max lo (Ex.min hi y)

/-- claim "program and clipped output differ by at most `eps`" -/
def Pr.within (d : ℕ) (lo hi eps : Ex) : Pr Ex → Cl
  | ret e => Cl.and (Cl.le (Ex.sub e (clipEx lo hi (Ex.var d))) eps) (Cl.le (Ex.sub (clipEx lo hi (Ex.var d)) e) eps)
  | ite e f p q => Cl.ite e f (p.within d lo hi eps) (q.within d lo hi eps)

/-- largest variable index used, plus one -/
def Ex.vars : Ex → ℕ
  | var i => i + 1
  | num _ _ _ => 0
  | smul _ _ _ e => e.vars
  | add e f => Nat.max e.vars f.vars
  | sub e f => Nat.max e.vars f.vars
  | mul e f => Nat.max e.vars f.vars
  | max e f => Nat.max e.vars f.vars
  | min e f => Nat.max e.vars f.vars

def Pr.varsL : Pr ℕ → ℕ
  | ret _ => 0
  | ite e f p q => Nat.max (Nat.max e.vars f.vars) (Nat.max p.varsL q.varsL)

def Pr.varsE : Pr Ex → ℕ
  | ret e => e.vars
  | ite e f p q => Nat.max (Nat.max e.vars f.vars) (Nat.max p.varsE q.varsE)

theorem Ex.eval_append {x y : List ℝ} : ∀ (e : Ex), e.vars ≤ x.length → e.eval (x ++ y) = e.eval x
  | .var i, h => by
      have hi : i < x.length := h
      simp [Ex.eval, List.getD_eq_getElem?_getD, List.getElem?_append_left hi]
  | .num _ _ _, _ => rfl
  | .smul _ _ _ e, h => by simp only [Ex.eval]; rw [eval_append e h]
  | .add e f, h => by simp only [Ex.eval]; rw [eval_append e ((Nat.le_max_left _ _).trans h), eval_append f ((Nat.le_max_right _ _).trans h)]
  | .sub e f, h => by simp only [Ex.eval]; rw [eval_append e ((Nat.le_max_left _ _).trans h), eval_append f ((Nat.le_max_right _ _).trans h)]
  | .mul e f, h => by simp only [Ex.eval]; rw [eval_append e ((Nat.le_max_left _ _).trans h), eval_append f ((Nat.le_max_right _ _).trans h)]
  | .max e f, h => by simp only [Ex.eval]; rw [eval_append e ((Nat.le_max_left _ _).trans h), eval_append f ((Nat.le_max_right _ _).trans h)]
  | .min e f, h => by simp only [Ex.eval]; rw [eval_append e ((Nat.le_max_left _ _).trans h), eval_append f ((Nat.le_max_right _ _).trans h)]

theorem getD_append_right' (x y : List ℝ) (j : ℕ) : (x ++ y).getD (x.length + j) 0 = y.getD j 0 := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_append_right]

theorem pickClaim_holds (x y : List ℝ) (k : ℕ) : ∀ m, (pickClaim x.length k m).holds (x ++ y) → ∀ j < m, j ≠ k → y.getD j 0 < y.getD k 0
  | 0, _, j, hj, _ => by omega
  | m + 1, h, j, hj, hne => by
      unfold pickClaim at h
      by_cases hm : m = k
      · rw [ite_eq_left hm] at h; exact pickClaim_holds x y k m h j (by omega) hne
      · rw [ite_eq_right hm] at h
        rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
        · exact pickClaim_holds x y k m h.2 j hj hne
        · have := h.1; simp only [Cl.holds, Ex.eval, getD_append_right'] at this; exact this

theorem labels_holds {x y : List ℝ} {m : ℕ} (hy : y.length = m) : ∀ (p : Pr ℕ), p.varsL ≤ x.length → (p.labels x.length m).holds (x ++ y) →
    ∀ j < y.length, j ≠ p.run x → y.getD j 0 < y.getD (p.run x) 0
  | .ret k, _, h => fun j hj hne => pickClaim_holds x y k m h j (hy ▸ hj) hne
  | .ite e f p q, hv, h => by
      simp only [Pr.varsL] at hv
      have h1 := (Nat.le_max_left _ _).trans hv
      have h2 := (Nat.le_max_right _ _).trans hv
      simp only [Pr.labels, Cl.holds] at h
      rw [Ex.eval_append e ((Nat.le_max_left _ _).trans h1), Ex.eval_append f ((Nat.le_max_right _ _).trans h1)] at h
      unfold Pr.run
      by_cases hc : e.eval x ≤ f.eval x
      · rw [ite_eq_left hc]; exact labels_holds hy p ((Nat.le_max_left _ _).trans h2) (h.1 hc)
      · rw [ite_eq_right hc]; exact labels_holds hy q ((Nat.le_max_right _ _).trans h2) (h.2 (not_le.1 hc))

theorem within_holds {x y : List ℝ} {lo hi eps : Ex} (h0 : lo.vars = 0 ∧ hi.vars = 0 ∧ eps.vars = 0) : ∀ (p : Pr Ex), p.varsE ≤ x.length →
    (p.within x.length lo hi eps).holds (x ++ y) → |(p.run x).eval x - Max.max (lo.eval []) (Min.min (hi.eval []) (y.getD 0 0))| ≤ eps.eval []
  | .ret e, hv, h => by
      have c : ∀ g : Ex, g.vars = 0 → g.eval (x ++ y) = g.eval [] := by
        intro g hg; have := Ex.eval_append (x := []) (y := x ++ y) g (by simp [hg]); simpa using this
      have hy : (Ex.var x.length).eval (x ++ y) = y.getD 0 0 := by simpa [Ex.eval] using getD_append_right' x y 0
      simp only [Pr.within, Cl.holds, clipEx, Ex.eval] at h
      simp only [Ex.eval] at hy
      rw [hy, c lo h0.1, c hi h0.2.1, c eps h0.2.2, Ex.eval_append e hv] at h
      show |e.eval x - _| ≤ _
      exact abs_le.2 ⟨by linarith [h.2], h.1⟩
  | .ite e f p q, hv, h => by
      simp only [Pr.varsE] at hv
      have h1 := (Nat.le_max_left _ _).trans hv
      have h2 := (Nat.le_max_right _ _).trans hv
      simp only [Pr.within, Cl.holds] at h
      rw [Ex.eval_append e ((Nat.le_max_left _ _).trans h1), Ex.eval_append f ((Nat.le_max_right _ _).trans h1)] at h
      unfold Pr.run
      by_cases hc : e.eval x ≤ f.eval x
      · rw [ite_eq_left hc]; exact within_holds h0 p ((Nat.le_max_left _ _).trans h2) (h.1 hc)
      · rw [ite_eq_right hc]; exact within_holds h0 q ((Nat.le_max_right _ _).trans h2) (h.2 (not_le.1 hc))

theorem mnet_length : ∀ {N : List Layer} {x y : List ℝ} (hN : N ≠ []), MNet N x y → y.length = (N.getLast hN).W.length
  | [], _, _, hN, _ => absurd rfl hN
  | [L], _, _, _, h => mrows_length h
  | _ :: L' :: Ls, _, _, _, h => by
      obtain ⟨z, _, h⟩ := h
      rw [List.getLast_cons (by simp)]; exact mnet_length (by simp) h

/-- the box `[-1, 1]^d` -/
def unitBox (d : ℕ) : Set (Fin d → ℝ) := {x | ∀ i, |x i| ≤ 1}

/-- the engine's name for `[-1, 1]^d` -/
def box1 (H S0 d : ℕ) : IBox := List.replicate d (H, S0)

theorem cube_box1 {H S0 d : ℕ} (hS : 0 < S0) : cube (cR H S0 d (box1 H S0 d)) (hR S0 d (box1 H S0 d)) = unitBox d := by
  have g : ∀ k : Fin d, (box1 H S0 d).getD k (0, 0) = (H, S0) := by
    intro k; simp [box1, List.getD_eq_getElem?_getD]
  have S0' : (S0 : ℝ) ≠ 0 := by positivity
  ext x; simp only [cube, unitBox, Set.mem_ofPred_eq, cR, hR, g, sub_self, zero_div, sub_zero, div_self S0']

/-- **Actions and classes.** On `[-1,1]^d` the inputs `x` with the following defect have at most the counted share of the volume:
for some `x'` that is `x` up to rounding (`x` itself included), some machine evaluation of the network on `x'` does not pick
what the program says for the same `x'`. -/
theorem agree_volume {P : Setup} {N : List Layer} (ok : SetupOK P N) {p : Pr ℕ} {m : ℕ} (hc : P.claim = p.labels P.d m) (hv : p.varsL ≤ P.d) (hl : p.maxLabel < m)
    (hm : ∀ hN : N ≠ [], (N.getLast hN).W.length = m) {t : Tr} {T K D : ℕ} (hD : 0 < D) (h : D * treeN P t T (box1 P.H P.S0 P.d) ≤ K * 2 ^ (20 + T)) :
    volume {x | x ∈ unitBox P.d ∧ ¬ ∀ x' y, Near x' x → MNet N (List.ofFn x') y → Picks y (p.run (List.ofFn x'))} ≤ ENNReal.ofReal (K / D) * volume (unitBox P.d) := by
  have hN : N ≠ [] := ok.2.2.2.2.1
  have := tree_volume ok t T (b := box1 P.H P.S0 P.d) (by simp [box1])
  rw [cube_box1 ok.2.1] at this
  refine (measure_mono ?_).trans (this.trans (mul_le_mul' (ENNReal.ofReal_le_ofReal ?_) le_rfl))
  · rintro x ⟨hx, hbad⟩
    refine ⟨hx, fun good => hbad fun x' y hn hy => ?_⟩
    have hg := good x' y hn hy
    rw [hc] at hg
    have lx : (List.ofFn x').length = P.d := by simp
    have ly : y.length = m := by rw [mnet_length hN hy, hm hN]
    refine ⟨by rw [ly]; exact (p.run_le _).trans_lt hl, labels_holds (m := m) ly p (by rw [lx]; exact hv) ?_⟩
    rw [lx]; exact hg
  · have D0 : (0 : ℝ) < D := by exact_mod_cast hD
    rw [div_le_div_iff₀ (by positivity) D0, mul_comm]; exact_mod_cast h

/-- **One clipped output.** On all of `[-1,1]^d`, program and network differ by at most `eps`, for every machine evaluation,
both read at the same rounded input. -/
theorem agree_within {P : Setup} {N : List Layer} (ok : SetupOK P N) {p : Pr Ex} {lo hi eps : Ex} (h0 : lo.vars = 0 ∧ hi.vars = 0 ∧ eps.vars = 0)
    (hc : P.claim = p.within P.d lo hi eps) (hv : p.varsE ≤ P.d) {t : Tr} (h : treeB P t (box1 P.H P.S0 P.d) = true) {x x' : Fin P.d → ℝ} (hx : x ∈ unitBox P.d) (hn : Near x' x)
    {y : List ℝ} (hy : MNet N (List.ofFn x') y) :
    |(p.run (List.ofFn x')).eval (List.ofFn x') - Max.max (lo.eval []) (Min.min (hi.eval []) (y.getD 0 0))| ≤ eps.eval [] := by
  have hg := tree_all ok t (b := box1 P.H P.S0 P.d) (by simp [box1]) h x (by rw [cube_box1 ok.2.1]; exact hx) x' y hn hy
  rw [hc] at hg
  have lx : (List.ofFn x').length = P.d := by simp
  exact within_holds h0 p (by rw [lx]; exact hv) (by rw [lx]; exact hg)

/-! ## finite domains -/

/-- run the engine on one input with entries 0 and 1 and check a claim about the outputs -/
noncomputable def pointB (H Z S0 r0 Sout : ℕ) (layers : List PLayer) (c : Cl) (x : List ℕ) : Bool :=
  netK false (Nat.mul 2 H) H 1 H Z layers (@List.rec ℕ (fun _ => List (ℕ × ℕ)) [] (fun t _ ih => (Nat.add H (Nat.mul t S0), Nat.mul t r0) :: ih) x) fun o => clB (Nat.mul 2 H) H 1 H (envOf Sout o []) c

theorem pointB_sound {H Z S0 r0 Sout nin : ℕ} {layers : List PLayer} {N : List Layer} {c : Cl} {x : List ℕ} (hH : S0 < H) (hS0 : 0 < S0) (hr : (2 * nin + 2) * S0 ≤ r0 * 2 ^ 23)
    (hN : N ≠ []) (hS : Sout = outScale S0 N) (ok : NetOK H 1 H Z S0 S0 nin N layers) (hx : ∀ t ∈ x, t ≤ 1) (hl : x.length = nin) (h : pointB H Z S0 r0 Sout layers c x = true) {y : List ℝ}
    (hy : MNet N (x.map fun t : ℕ => (t : ℝ)) y) : c.holds y := by
  have o1 : off (2 * H) H 1 = H := by rw [off_succ, off_zero]; rfl
  set ins : List (ℕ × ℕ) := @List.rec ℕ (fun _ => List (ℕ × ℕ)) [] (fun t _ ih => (Nat.add H (Nat.mul t S0), Nat.mul t r0) :: ih) x with hins
  have hin : List.Forall₂ (Enc (2 * H) H (S0 : ℕ) [1] S0 (2 * nin + 2)) ins (x.map fun t : ℕ => (t : ℝ)) := by
    rw [hins]; clear hins hy h hl
    induction x with
    | nil => exact List.Forall₂.nil
    | cons t x ih =>
      refine List.Forall₂.cons ?_ (ih fun u hu => hx u (List.mem_cons_of_mem _ hu))
      have ht := hx t (by simp)
      have tS : t * S0 ≤ S0 := by nlinarith
      have m : (H + t * S0) % (2 * H) = H + t * S0 := Nat.mod_eq_of_lt (by omega)
      have d : (H + t * S0) / (2 * H) = 0 := Nat.div_eq_of_lt (by omega)
      have ht' : (t : ℝ) ≤ 1 := by exact_mod_cast ht
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · show |((S0 : ℕ) : ℝ) * t - val (2 * H) H [1] (H + t * S0)| + ((2 * nin + 2 : ℕ) : ℝ) / 2 ^ 23 * |((S0 : ℕ) : ℝ) * t| ≤ ((t * r0 : ℕ) : ℝ)
        have v : val (2 * H) H [1] (H + t * S0) = S0 * t := by simp only [val, m]; push_cast; ring
        rw [v, sub_self, abs_zero, zero_add, abs_of_nonneg (by positivity)]
        have h1 : ((2 * nin + 2 : ℕ) : ℝ) * S0 ≤ r0 * 2 ^ 23 := by exact_mod_cast hr
        rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; push_cast at h1 ⊢
        nlinarith [mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ t)]
      · rw [abs_of_nonneg (by positivity)]; exact mul_le_of_le_one_right (by positivity) ht'
      · show (H + t * S0) % (2 * H) ≤ _; rw [m]; omega
      · show H ≤ (H + t * S0) % (2 * H) + _; rw [m]; omega
      · exact d
  have lin : ins.length = nin := by rw [hin.length_eq, List.length_map, hl]
  have h' : netK false (2 * H) H (([] : List ℝ).length + 1) (off (2 * H) H (([] : List ℝ).length + 1)) Z layers ins (fun o => clB (2 * H) H 1 H (envOf Sout o []) c) = true := by
    rw [List.length_nil, zero_add, o1]; exact h
  have := netK_sound (X := 2 * H) (H := H) rfl (bot := false) (v := true) (Z := Z) (ξs := []) (by simp) N layers S0 S0 nin ins _ y
    (fun o => clB (2 * H) H 1 H (envOf Sout o []) c) hN hS0 (by simpa [o1] using ok) hin lin hy h'
  rcases this with h0 | ⟨o, A, hA, h1, h2⟩
  · exact absurd h0 (by simp)
  have henv : EnvOK (2 * H) H [1] (envOf Sout o []) (y ++ []) := by rw [hS]; exact envOf_ok (outScale_pos hS0 N) hA h2 List.Forall₂.nil
  rw [List.append_nil] at henv
  exact clB_sound (X := 2 * H) (ξs := []) rfl (by omega) (by simp) henv c (by simpa [o1] using h1)

/-- all numbers below `n` -/
noncomputable def allB (f : ℕ → Bool) (n : ℕ) : Bool := @Nat.rec (fun _ => Bool) true (fun k ih => bif' (f k) ih false) n

theorem allB_spec {f : ℕ → Bool} : ∀ {n : ℕ}, allB f n = true → ∀ k < n, f k = true
  | 0, _, k, hk => by omega
  | n + 1, h, k, hk => by
      change bif' (f n) (allB f n) false = true at h
      cases hf : f n with
      | false => rw [hf] at h; exact absurd h (by simp)
      | true =>
        rw [hf] at h
        rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
        · exact allB_spec h k hk
        · exact hf

/-- `Picks` as a claim about outputs alone -/
theorem pick_holds0 {y : List ℝ} {k m : ℕ} (hy : y.length = m) (hk : k < m) (h : (pickClaim 0 k m).holds y) : Picks y k :=
  ⟨hy ▸ hk, fun j hj hne => pickClaim_holds [] y k m (by simpa using h) j (hy ▸ hj) hne⟩

/-- `bits` has one entry, 0 or 1, for each output: 1 where the output is positive, 0 where it is negative (an output 0 is excluded). -/
def Bits (y : List ℝ) (bits : List ℕ) : Prop :=
  bits.length = y.length ∧ ∀ i < y.length, (bits.getD i 0 = 1 ∧ 0 < y.getD i 0) ∨ (bits.getD i 0 = 0 ∧ y.getD i 0 < 0)

def bitsClaim (bits : List ℕ) : ℕ → Cl
  | 0 => Cl.tt
  | m + 1 => Cl.and (if bits.getD m 0 = 1 then Cl.lt (Ex.num false 0 1) (Ex.var m) else Cl.lt (Ex.var m) (Ex.num false 0 1)) (bitsClaim bits m)

theorem bitsClaim_holds {y : List ℝ} (bits : List ℕ) (h01 : ∀ b ∈ bits, b ≤ 1) : ∀ m, m ≤ bits.length → (bitsClaim bits m).holds y →
    ∀ i < m, (bits.getD i 0 = 1 ∧ 0 < y.getD i 0) ∨ (bits.getD i 0 = 0 ∧ y.getD i 0 < 0)
  | 0, _, _, i, hi => by omega
  | m + 1, hm, h, i, hi => by
      rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
      · exact bitsClaim_holds bits h01 m (by omega) h.2 i hi
      · have h1 := h.1
        by_cases hb : bits.getD i 0 = 1
        · rw [ite_eq_left hb] at h1; simp only [Cl.holds, Ex.eval, sgn] at h1; exact Or.inl ⟨hb, by simpa using h1⟩
        · rw [ite_eq_right hb] at h1; simp only [Cl.holds, Ex.eval, sgn] at h1
          have hlt : i < bits.length := by omega
          have : bits.getD i 0 ≤ 1 := by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlt]; exact h01 _ (List.getElem_mem _)
          exact Or.inr ⟨by omega, by simpa using h1⟩

/-- `Bits` from its claim and two small checks on the program's answer -/
theorem bits_holds0 {y : List ℝ} {bits : List ℕ} {m : ℕ} (hy : y.length = m) (hb : (Nat.beq bits.length m && bits.all fun b => Nat.ble b 1) = true)
    (h : (bitsClaim bits m).holds y) : Bits y bits := by
  simp only [Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, Nat.ble_eq] at hb
  exact ⟨by rw [hb.1, hy], fun i hi => bitsClaim_holds bits hb.2 m (by omega) h i (hy ▸ hi)⟩

end PR
