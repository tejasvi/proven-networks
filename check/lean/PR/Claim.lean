import PR.Expr

/-! # Claims about inputs and outputs, and how a box is judged

`clB` answers yes only if the claim holds everywhere in the box. `clR` may also answer with a list of strips: the claim holds
except where a point lies in one of them. A strip starts at the line where the program changes its answer and ends where the
network has certainly followed. -/

namespace PR

inductive Cl
  | tt
  | lt (e f : Ex)
  | le (e f : Ex)
  | and (c d : Cl)
  | ite (e f : Ex) (c d : Cl)   -- if `e ≤ f` then `c` else `d`

def Cl.holds (vs : List ℝ) : Cl → Prop
  | tt => True
  | lt e f => e.eval vs < f.eval vs
  | le e f => e.eval vs ≤ f.eval vs
  | and c d => c.holds vs ∧ d.holds vs
  | ite e f c d => (e.eval vs ≤ f.eval vs → c.holds vs) ∧ (f.eval vs < e.eval vs → d.holds vs)

/-- the points with `-r ≤ A` and `κ A ≤ ρ - L`, where `A`, `L` are the affine functions with digits `a`, `l`;
`i` is the axis along which its volume is measured -/
structure Strip where
  a : ℕ
  r : ℕ
  κ : ℕ
  ρ : ℕ
  l : ℕ
  i : ℕ

def Strip.hit (X H : ℕ) (ξ : List ℝ) (s : Strip) : Prop :=
  -(s.r : ℝ) ≤ val X H ξ s.a ∧ (s.κ : ℝ) * val X H ξ s.a ≤ s.ρ - val X H ξ s.l

/-- verdict on a box -/
inductive Res
  | bad
  | ok
  | strips (l : List Strip)

section engine
variable (X H n Off : ℕ)

/-- total radius around the lowest digit -/
noncomputable def rad0 (a r : ℕ) : ℕ := Nat.add (radD X H (Nat.pred n) (Nat.div a X)) r

/-- certainly `≥ 0` -/
noncomputable def ge0 (a r : ℕ) : Bool := Nat.ble (Nat.add H (rad0 X H n a r)) (Nat.mod a X)
/-- certainly `> 0` -/
noncomputable def gt0 (a r : ℕ) : Bool := Nat.ble (Nat.succ (Nat.add H (rad0 X H n a r))) (Nat.mod a X)
/-- certainly `< 0` -/
noncomputable def lt0 (a r : ℕ) : Bool := Nat.ble (Nat.succ (Nat.add (Nat.mod a X) (rad0 X H n a r))) H

noncomputable def clB (env : List (ℕ × ℕ × ℕ)) (c : Cl) : Bool :=
  @Cl.rec (fun _ => Bool) true
    (fun e f => exK false X H n Off env (Ex.sub f e) fun a r _ => gt0 X H n a r)
    (fun e f => exK false X H n Off env (Ex.sub f e) fun a r _ => ge0 X H n a r)
    (fun _ _ b₁ b₂ => bif' b₁ b₂ false)
    (fun e f _ _ b₁ b₂ => exK false X H n Off env (Ex.sub f e) fun a r _ => bif' (ge0 X H n a r) b₁ (bif' (lt0 X H n a r) b₂ (bif' b₁ b₂ false)))
    c

/-- `256`-fold precision is not enough for slopes of very different scale -/
def Q : ℕ := 18446744073709551616

noncomputable def digit (i a : ℕ) : ℕ := Nat.mod (Nat.div a (Nat.pow X i)) X

/-- slope of `a` over slope of `d` along axis `i`, times `Q`; zero if the signs differ (any value would be sound) -/
noncomputable def ratio (i a d : ℕ) : ℕ :=
  (fun p q => Nat.div (Nat.mul Q (Nat.add (Nat.mul (Nat.sub p H) (Nat.sub q H)) (Nat.mul (Nat.sub H p) (Nat.sub H q))))
    (Nat.mul (Nat.add (Nat.sub q H) (Nat.sub H q)) (Nat.add (Nat.sub q H) (Nat.sub H q)))) (digit X i a) (digit X i d)

/-- where can the atom `a > 0` fail, given that `d ≥ -rd`? nowhere, in one strip, or unknown -/
noncomputable def stripAtom (d rd i a r : ℕ) (k : List Strip → Res) : Res :=
  bif' (gt0 X H n a r) (k [])
    ((fun κ => bif' (Nat.beq κ 0) Res.bad (subK Res.bad X H n Off Q a κ d fun l => k [⟨d, rd, κ, Nat.mul Q r, l, i⟩])) (ratio X H i a d))

noncomputable def stripsK (env : List (ℕ × ℕ × ℕ)) (i : ℕ) (c : Cl) : ℕ → ℕ → (List Strip → Res) → Res :=
  @Cl.rec (fun _ => ℕ → ℕ → (List Strip → Res) → Res) (fun _ _ k => k [])
    (fun e f d rd k => exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => stripAtom X H n Off d rd i a r k)
    (fun e f d rd k => exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => stripAtom X H n Off d rd i a r k)
    (fun _ _ ih₁ ih₂ d rd k => ih₁ d rd fun s₁ => ih₂ d rd fun s₂ => k (s₁ ++ s₂))
    (fun e f _ _ ih₁ ih₂ d rd k => exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => bif' (ge0 X H n a r) (ih₁ d rd k) (bif' (lt0 X H n a r) (ih₂ d rd k) Res.bad))
    c

noncomputable def resAnd (a b : Res) : Res := @Res.rec (fun _ => Res) Res.bad b (fun p => @Res.rec (fun _ => Res) Res.bad (Res.strips p) (fun q => Res.strips (p ++ q)) b) a

noncomputable def clR (env : List (ℕ × ℕ × ℕ)) (i : ℕ) (c : Cl) : Res :=
  @Cl.rec (fun _ => Res) Res.ok
    (fun e f => exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => bif' (gt0 X H n a r) Res.ok Res.bad)
    (fun e f => exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => bif' (ge0 X H n a r) Res.ok Res.bad)
    (fun _ _ r₁ r₂ => resAnd r₁ r₂)
    (fun e f c d r₁ r₂ => exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => bif' (ge0 X H n a r) r₁ (bif' (lt0 X H n a r) r₂
      (stripsK X H n Off env i c a r fun s₁ => subK Res.bad X H n Off 0 Off 1 a fun b => stripsK X H n Off env i d b r fun s₂ => Res.strips (s₁ ++ s₂))))
    c
end engine

section equations
variable (X H n Off : ℕ) (env : List (ℕ × ℕ × ℕ)) (i : ℕ) (e f : Ex) (c d : Cl)
theorem clB_lt : clB X H n Off env (.lt e f) = exK false X H n Off env (Ex.sub f e) fun a r _ => gt0 X H n a r := rfl
theorem clB_le : clB X H n Off env (.le e f) = exK false X H n Off env (Ex.sub f e) fun a r _ => ge0 X H n a r := rfl
theorem clB_ite : clB X H n Off env (.ite e f c d) = exK false X H n Off env (Ex.sub f e) fun a r _ => bif' (ge0 X H n a r) (clB X H n Off env c) (bif' (lt0 X H n a r) (clB X H n Off env d) (bif' (clB X H n Off env c) (clB X H n Off env d) false)) := rfl
theorem stripsK_lt (x rx : ℕ) (k : List Strip → Res) : stripsK X H n Off env i (.lt e f) x rx k = exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => stripAtom X H n Off x rx i a r k := rfl
theorem stripsK_le (x rx : ℕ) (k : List Strip → Res) : stripsK X H n Off env i (.le e f) x rx k = exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => stripAtom X H n Off x rx i a r k := rfl
theorem stripsK_ite (x rx : ℕ) (k : List Strip → Res) : stripsK X H n Off env i (.ite e f c d) x rx k = exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => bif' (ge0 X H n a r) (stripsK X H n Off env i c x rx k) (bif' (lt0 X H n a r) (stripsK X H n Off env i d x rx k) Res.bad) := rfl
theorem clR_lt : clR X H n Off env i (.lt e f) = exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => bif' (gt0 X H n a r) Res.ok Res.bad := rfl
theorem clR_le : clR X H n Off env i (.le e f) = exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => bif' (ge0 X H n a r) Res.ok Res.bad := rfl
theorem clR_ite : clR X H n Off env i (.ite e f c d) = exK Res.bad X H n Off env (Ex.sub f e) fun a r _ => bif' (ge0 X H n a r) (clR X H n Off env i c) (bif' (lt0 X H n a r) (clR X H n Off env i d)
      (stripsK X H n Off env i c a r fun s₁ => subK Res.bad X H n Off 0 Off 1 a fun b => stripsK X H n Off env i d b r fun s₂ => Res.strips (s₁ ++ s₂))) := rfl
end equations

section sound
variable {X H : ℕ} {ξs : List ℝ}

theorem rad0_spec (hξ : ∀ t ∈ ξs, |t| ≤ 1) {a r s : ℕ} {t : ℝ} (h : EncP X H (1 :: ξs) a r s t) :
    |(s : ℝ) * t - (((a % X : ℕ) : ℝ) - H)| ≤ rad0 X H (ξs.length + 1) a r := by
  obtain ⟨_, h2, _⟩ := h
  have g := abs_val_le (X := X) (H := H) ξs hξ (a / X)
  have hv : val X H (1 :: ξs) a = ((a % X : ℕ) : ℝ) - H + val X H ξs (a / X) := by simp only [val, mul_one]
  have : (s : ℝ) * t - (((a % X : ℕ) : ℝ) - H) = ((s : ℝ) * t - val X H (1 :: ξs) a) + val X H ξs (a / X) := by rw [hv]; ring
  rw [this]
  have e : ((rad0 X H (ξs.length + 1) a r : ℕ) : ℝ) = radD X H ξs.length (a / X) + r := by
    show ((radD X H ξs.length (a / X) + r : ℕ) : ℝ) = _; push_cast; rfl
  rw [e]; exact (abs_add_le _ _).trans (by linarith)

theorem ge0_sound (hξ : ∀ t ∈ ξs, |t| ≤ 1) {a r s : ℕ} {t : ℝ} (h : EncP X H (1 :: ξs) a r s t) (hb : ge0 X H (ξs.length + 1) a r = true) : 0 ≤ t := by
  have e := abs_le.1 (rad0_spec hξ h)
  unfold ge0 at hb; rw [Nat.ble_eq] at hb
  have hb : ((H + rad0 X H (ξs.length + 1) a r : ℕ) : ℝ) ≤ ((a % X : ℕ) : ℝ) := by exact_mod_cast hb
  push_cast at hb
  have s0 : (0 : ℝ) < s := by exact_mod_cast h.1
  by_contra hn; push Not at hn
  nlinarith [mul_neg_of_pos_of_neg s0 hn, e.1]

theorem gt0_sound (hξ : ∀ t ∈ ξs, |t| ≤ 1) {a r s : ℕ} {t : ℝ} (h : EncP X H (1 :: ξs) a r s t) (hb : gt0 X H (ξs.length + 1) a r = true) : 0 < t := by
  have e := abs_le.1 (rad0_spec hξ h)
  unfold gt0 at hb; rw [Nat.ble_eq] at hb
  have hb : ((H + rad0 X H (ξs.length + 1) a r + 1 : ℕ) : ℝ) ≤ ((a % X : ℕ) : ℝ) := by exact_mod_cast hb
  push_cast at hb
  have s0 : (0 : ℝ) < s := by exact_mod_cast h.1
  by_contra hn; push Not at hn
  nlinarith [mul_nonpos_of_nonneg_of_nonpos s0.le hn, e.1]

theorem lt0_sound (hξ : ∀ t ∈ ξs, |t| ≤ 1) {a r s : ℕ} {t : ℝ} (h : EncP X H (1 :: ξs) a r s t) (hb : lt0 X H (ξs.length + 1) a r = true) : t < 0 := by
  have e := abs_le.1 (rad0_spec hξ h)
  unfold lt0 at hb; rw [Nat.ble_eq] at hb
  have hb : ((a % X + rad0 X H (ξs.length + 1) a r + 1 : ℕ) : ℝ) ≤ (H : ℝ) := by exact_mod_cast hb
  push_cast at hb
  have s0 : (0 : ℝ) < s := by exact_mod_cast h.1
  by_contra hn; push Not at hn
  nlinarith [mul_nonneg s0.le hn, e.2]

variable {env : List (ℕ × ℕ × ℕ)} {vs : List ℝ}

theorem clB_sound (hX : X = 2 * H) (H0 : 0 < H) (hξ : ∀ t ∈ ξs, |t| ≤ 1) (henv : EnvOK X H (1 :: ξs) env vs) (c : Cl)
    (h : clB X H (ξs.length + 1) (off X H (ξs.length + 1)) env c = true) : c.holds vs := by
  induction c with
  | tt => trivial
  | lt e f =>
    rw [clB_lt] at h
    rcases exK_sound hX hξ H0 henv (Ex.sub f e) h with h0 | ⟨a, r, s, h1, h2⟩
    · exact absurd h0 (by simp)
    · exact sub_pos.1 (gt0_sound hξ h2 h1)
  | le e f =>
    rw [clB_le] at h
    rcases exK_sound hX hξ H0 henv (Ex.sub f e) h with h0 | ⟨a, r, s, h1, h2⟩
    · exact absurd h0 (by simp)
    · exact sub_nonneg.1 (ge0_sound hξ h2 h1)
  | and c d ih₁ ih₂ =>
    change bif' (clB X H _ _ env c) (clB X H _ _ env d) false = true at h
    cases h1 : clB X H (ξs.length + 1) (off X H (ξs.length + 1)) env c with
    | false => rw [h1] at h; exact absurd h (by simp)
    | true => rw [h1] at h; exact ⟨ih₁ h1, ih₂ h⟩
  | ite e f c d ih₁ ih₂ =>
    rw [clB_ite] at h
    rcases exK_sound hX hξ H0 henv (Ex.sub f e) h with h0 | ⟨a, r, s, h1, h2⟩
    · exact absurd h0 (by simp)
    cases g : ge0 X H (ξs.length + 1) a r with
    | true => rw [g] at h1; exact ⟨fun _ => ih₁ h1, fun hh => absurd (sub_nonneg.1 (ge0_sound hξ h2 g)) (not_le.2 hh)⟩
    | false =>
      rw [g, bif'_false] at h1
      cases l : lt0 X H (ξs.length + 1) a r with
      | true => rw [l] at h1; exact ⟨fun hh => absurd (sub_neg.1 (lt0_sound hξ h2 l)) (not_lt.2 hh), fun _ => ih₂ h1⟩
      | false =>
        rw [l, bif'_false] at h1
        cases b1 : clB X H (ξs.length + 1) (off X H (ξs.length + 1)) env c with
        | false => rw [b1] at h1; exact absurd h1 (by simp)
        | true => rw [b1] at h1; exact ⟨fun _ => ih₁ b1, fun _ => ih₂ h1⟩

theorem stripAtom_sound (hX : X = 2 * H) (hξ : ∀ t ∈ ξs, |t| ≤ 1) {d rd i a r s A : ℕ} {t : ℝ} (h : EncP X H (1 :: ξs) a r s t) (hd : Small X H A (ξs.length + 1) d)
    {k : List Strip → Res} {w : Res} (hk : stripAtom X H (ξs.length + 1) (off X H (ξs.length + 1)) d rd i a r k = w) :
    w = Res.bad ∨ ∃ S, k S = w ∧ (-(rd : ℝ) ≤ val X H (1 :: ξs) d → 0 < t ∨ ∃ σ ∈ S, σ.hit X H (1 :: ξs)) := by
  unfold stripAtom at hk
  cases g : gt0 X H (ξs.length + 1) a r with
  | true => rw [g, bif'_true] at hk; exact Or.inr ⟨[], hk, fun _ => Or.inl (gt0_sound hξ h g)⟩
  | false =>
    rw [g, bif'_false] at hk
    set κ := ratio X H i a d
    cases kz : Nat.beq κ 0 with
    | true => simp only [kz] at hk; exact Or.inl hk.symm
    | false =>
      simp only [kz] at hk
      obtain ⟨s0, h2, A₁, _, S₁⟩ := h
      rcases subK_sound hX S₁ hd hk with h0 | ⟨l, h3, h4, _⟩
      · exact Or.inl h0
      refine Or.inr ⟨_, h3, fun hdr => ?_⟩
      by_cases ht : 0 < t
      · exact Or.inl ht
      · refine Or.inr ⟨_, List.mem_singleton.2 rfl, hdr, ?_⟩
        push Not at ht
        have b := abs_le.1 h2
        have s0' : (0 : ℝ) < s := by exact_mod_cast s0
        have q0 : (0 : ℝ) ≤ Q := by positivity
        have h5 : val X H (1 :: ξs) a ≤ r := by nlinarith [mul_nonpos_of_nonneg_of_nonpos s0'.le ht, b.1]
        have h6 := mul_le_mul_of_nonneg_left h5 q0
        have e : ((Nat.mul Q r : ℕ) : ℝ) = Q * r := by push_cast [Nat.mul_eq]; ring
        show (κ : ℝ) * val X H (1 :: ξs) d ≤ ((Nat.mul Q r : ℕ) : ℝ) - val X H (1 :: ξs) l
        rw [e, h4]; linarith

theorem stripsK_sound (hX : X = 2 * H) (H0 : 0 < H) (hξ : ∀ t ∈ ξs, |t| ≤ 1) (henv : EnvOK X H (1 :: ξs) env vs) (i : ℕ) (c : Cl) :
    ∀ {d rd A : ℕ} (_ : Small X H A (ξs.length + 1) d) {k : List Strip → Res} {w : Res},
      stripsK X H (ξs.length + 1) (off X H (ξs.length + 1)) env i c d rd k = w →
      w = Res.bad ∨ ∃ S, k S = w ∧ (-(rd : ℝ) ≤ val X H (1 :: ξs) d → c.holds vs ∨ ∃ σ ∈ S, σ.hit X H (1 :: ξs)) := by
  induction c with
  | tt => intro d rd A _ k w hk; exact Or.inr ⟨[], hk, fun _ => Or.inl trivial⟩
  | lt e f =>
    intro d rd A hd k w hk
    rw [stripsK_lt] at hk
    rcases exK_sound hX hξ H0 henv (Ex.sub f e) hk with h0 | ⟨a, r, s, h1, h2⟩
    · exact Or.inl h0
    rcases stripAtom_sound hX hξ h2 hd h1 with h0 | ⟨S, h3, h4⟩
    · exact Or.inl h0
    · exact Or.inr ⟨S, h3, fun hr => (h4 hr).imp (fun h => sub_pos.1 h) id⟩
  | le e f =>
    intro d rd A hd k w hk
    rw [stripsK_le] at hk
    rcases exK_sound hX hξ H0 henv (Ex.sub f e) hk with h0 | ⟨a, r, s, h1, h2⟩
    · exact Or.inl h0
    rcases stripAtom_sound hX hξ h2 hd h1 with h0 | ⟨S, h3, h4⟩
    · exact Or.inl h0
    · exact Or.inr ⟨S, h3, fun hr => (h4 hr).imp (fun h => (sub_pos.1 h).le) id⟩
  | and c d ih₁ ih₂ =>
    intro x rx A hd k w hk
    rcases ih₁ hd hk with h0 | ⟨S₁, h1, h2⟩
    · exact Or.inl h0
    rcases ih₂ hd h1 with h0 | ⟨S₂, h3, h4⟩
    · exact Or.inl h0
    refine Or.inr ⟨_, h3, fun hr => ?_⟩
    rcases h2 hr with h2 | ⟨σ, hσ, h2⟩
    · rcases h4 hr with h4 | ⟨σ, hσ, h4⟩
      · exact Or.inl ⟨h2, h4⟩
      · exact Or.inr ⟨σ, List.mem_append_right _ hσ, h4⟩
    · exact Or.inr ⟨σ, List.mem_append_left _ hσ, h2⟩
  | ite e f c d ih₁ ih₂ =>
    intro x rx A hd k w hk
    rw [stripsK_ite] at hk
    rcases exK_sound hX hξ H0 henv (Ex.sub f e) hk with h0 | ⟨a, r, s, h1, h2⟩
    · exact Or.inl h0
    cases g : ge0 X H (ξs.length + 1) a r with
    | true =>
      rw [g] at h1
      rcases ih₁ hd h1 with h0 | ⟨S, h3, h4⟩
      · exact Or.inl h0
      · exact Or.inr ⟨S, h3, fun hr => (h4 hr).imp (fun h => ⟨fun _ => h, fun hh => absurd (sub_nonneg.1 (ge0_sound hξ h2 g)) (not_le.2 hh)⟩) id⟩
    | false =>
      rw [g, bif'_false] at h1
      cases l : lt0 X H (ξs.length + 1) a r with
      | true =>
        rw [l] at h1
        rcases ih₂ hd h1 with h0 | ⟨S, h3, h4⟩
        · exact Or.inl h0
        · exact Or.inr ⟨S, h3, fun hr => (h4 hr).imp (fun h => ⟨fun hh => absurd (sub_neg.1 (lt0_sound hξ h2 l)) (not_lt.2 hh), fun _ => h⟩) id⟩
      | false => rw [l, bif'_false] at h1; exact Or.inl h1.symm

/-- what a verdict means for one point of the box -/
def Res.means (X H : ℕ) (ξ : List ℝ) (P : Prop) : Res → Prop
  | bad => True
  | ok => P
  | strips S => P ∨ ∃ σ ∈ S, σ.hit X H ξ

theorem resAnd_means {ξ : List ℝ} {P R : Prop} {a b : Res} (ha : a.means X H ξ P) (hb : b.means X H ξ R) : (resAnd a b).means X H ξ (P ∧ R) := by
  cases a with
  | bad => trivial
  | ok => cases b with
    | bad => trivial
    | ok => exact ⟨ha, hb⟩
    | strips q => exact hb.imp (fun h => ⟨ha, h⟩) id
  | strips p => cases b with
    | bad => trivial
    | ok => exact ha.imp (fun h => ⟨h, hb⟩) id
    | strips q =>
      rcases ha with ha | ⟨σ, hσ, h⟩
      · rcases hb with hb | ⟨σ, hσ, h⟩
        · exact Or.inl ⟨ha, hb⟩
        · exact Or.inr ⟨σ, List.mem_append_right _ hσ, h⟩
      · exact Or.inr ⟨σ, List.mem_append_left _ hσ, h⟩

theorem clR_sound (hX : X = 2 * H) (H0 : 0 < H) (hξ : ∀ t ∈ ξs, |t| ≤ 1) (henv : EnvOK X H (1 :: ξs) env vs) (i : ℕ) (c : Cl) :
    (clR X H (ξs.length + 1) (off X H (ξs.length + 1)) env i c).means X H (1 :: ξs) (c.holds vs) := by
  have off0 := (val_off hX H0 (1 :: ξs)).1
  have offS := (val_off hX H0 (1 :: ξs)).2
  simp only [List.length_cons] at off0 offS
  induction c with
  | tt => trivial
  | lt e f =>
    obtain ⟨w, hw⟩ : ∃ w, clR X H (ξs.length + 1) (off X H (ξs.length + 1)) env i (Cl.lt e f) = w := ⟨_, rfl⟩
    rw [hw]; rw [clR_lt] at hw
    rcases exK_sound hX hξ H0 henv (Ex.sub f e) hw with h0 | ⟨a, r, s, h1, h2⟩
    · rw [h0]; trivial
    cases g : gt0 X H (ξs.length + 1) a r with
    | true => rw [g] at h1; rw [← h1]; exact sub_pos.1 (gt0_sound hξ h2 g)
    | false => rw [g] at h1; rw [← h1]; trivial
  | le e f =>
    obtain ⟨w, hw⟩ : ∃ w, clR X H (ξs.length + 1) (off X H (ξs.length + 1)) env i (Cl.le e f) = w := ⟨_, rfl⟩
    rw [hw]; rw [clR_le] at hw
    rcases exK_sound hX hξ H0 henv (Ex.sub f e) hw with h0 | ⟨a, r, s, h1, h2⟩
    · rw [h0]; trivial
    cases g : ge0 X H (ξs.length + 1) a r with
    | true => rw [g] at h1; rw [← h1]; exact sub_nonneg.1 (ge0_sound hξ h2 g)
    | false => rw [g] at h1; rw [← h1]; trivial
  | and c d ih₁ ih₂ => exact resAnd_means ih₁ ih₂
  | ite e f c d ih₁ ih₂ =>
    obtain ⟨w, hw⟩ : ∃ w, clR X H (ξs.length + 1) (off X H (ξs.length + 1)) env i (Cl.ite e f c d) = w := ⟨_, rfl⟩
    rw [hw]; rw [clR_ite] at hw
    rcases exK_sound hX hξ H0 henv (Ex.sub f e) hw with h0 | ⟨a, r, s, h1, h2⟩
    · rw [h0]; trivial
    cases g : ge0 X H (ξs.length + 1) a r with
    | true =>
      rw [g] at h1
      have key : c.holds vs → (Cl.ite e f c d).holds vs := fun hc => ⟨fun _ => hc, fun hh => absurd (sub_nonneg.1 (ge0_sound hξ h2 g)) (not_le.2 hh)⟩
      have h1 : clR X H (ξs.length + 1) (off X H (ξs.length + 1)) env i c = w := h1
      rw [← h1]; revert ih₁
      cases clR X H (ξs.length + 1) (off X H (ξs.length + 1)) env i c with
      | bad => intro _; trivial
      | ok => exact key
      | strips _ => exact fun h => h.imp key id
    | false =>
      rw [g, bif'_false] at h1
      cases l : lt0 X H (ξs.length + 1) a r with
      | true =>
        rw [l] at h1
        have key : d.holds vs → (Cl.ite e f c d).holds vs := fun hd => ⟨fun hh => absurd (sub_neg.1 (lt0_sound hξ h2 l)) (not_lt.2 hh), fun _ => hd⟩
        have h1 : clR X H (ξs.length + 1) (off X H (ξs.length + 1)) env i d = w := h1
        rw [← h1]; revert ih₂
        cases clR X H (ξs.length + 1) (off X H (ξs.length + 1)) env i d with
        | bad => intro _; trivial
        | ok => exact key
        | strips _ => exact fun h => h.imp key id
      | false =>
        rw [l, bif'_false] at h1
        obtain ⟨s0, he, A, _, hS⟩ := h2
        have s0' : (0 : ℝ) < s := by exact_mod_cast s0
        have b' := abs_le.1 he
        rcases stripsK_sound hX H0 hξ henv i c (rd := r) hS h1 with h0 | ⟨S₁, h3, h4⟩
        · rw [h0]; trivial
        rcases subK_sound hX offS hS h3 with h0 | ⟨b, h5, h6, A', _, hS'⟩
        · rw [h0]; trivial
        rcases stripsK_sound hX H0 hξ henv i d (rd := r) hS' h5 with h0 | ⟨S₂, h7, h8⟩
        · rw [h0]; trivial
        rw [← h7]
        have hb : val X H (1 :: ξs) b = - val X H (1 :: ξs) a := by rw [h6, off0]; push_cast; ring
        rcases le_or_gt (e.eval vs) (f.eval vs) with hc | hc
        · -- the condition is true here
          have hpos : 0 ≤ (s : ℝ) * (Ex.sub f e).eval vs := mul_nonneg s0'.le (sub_nonneg.2 hc)
          rcases h4 (by linarith) with h | ⟨σ, hσ, h⟩
          · exact Or.inl ⟨fun _ => h, fun hh => absurd hc (not_le.2 hh)⟩
          · exact Or.inr ⟨σ, List.mem_append_left _ hσ, h⟩
        · have hneg : (s : ℝ) * (Ex.sub f e).eval vs ≤ 0 := mul_nonpos_of_nonneg_of_nonpos s0'.le (sub_nonpos.2 hc.le)
          rcases h8 (by rw [hb]; linarith) with h | ⟨σ, hσ, h⟩
          · exact Or.inl ⟨fun hh => absurd hh (not_le.2 hc), fun _ => h⟩
          · exact Or.inr ⟨σ, List.mem_append_right _ hσ, h⟩
end sound
end PR
