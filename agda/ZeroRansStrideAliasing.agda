{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroRansStrideAliasing where

open import Cubical.Foundations.Prelude

infix 4 _==_
_==_ : {A : Type} -> A -> A -> Type
_==_ = Path _

infixr 30 _>>_
_>>_ : {A : Type} {x y z : A} -> x == y -> y == z -> x == z
_>>_ {x = x} p q = subst (\ w -> x == w) q p

-- Pure 7-bit ASCII Cubical Agda formalization of zero-rans non-aliasing
-- pre-gate invariants:
--   1. Dual-coprime non-aliasing law: for any record period P >= 2 and
--      coprime strides (step1, step2), P cannot divide both step1 and step2
--      (even when P does not divide span, including prime/Fibonacci ratios).
--   2. Constructive Bezout witness -> Coprime, exact divisor-coprimality
--      (under the honest hypothesis R | span and Coprime step span), and
--      Bezout modular injectivity (delta * step divisible by R with
--      delta < R implies delta == 0, giving full phase coverage mod R).
--   3. Multi-byte window bounds safety: pos < span and span + w == n imply
--      pos + k < n for every k < w (zero out-of-bounds, no clamping needed).
--   4. Dual-half conjunction veto and gate-independent lossless roundtrip:
--      changing the pre-gate predicate never breaks decompress(compress(d)) == d.
--   5. Concrete aliasing witness (old n >> 6 step) vs dual-coprime knockout.
-- Constructive --cubical --safe proof with zero axioms, zero postulates,
-- and zero -WUnsupportedIndexedMatch warnings.

-- ---------------------------------------------------------------------------
-- 1. Core Booleans, Empty Type, Unit, Pair, Exists, Nat
-- ---------------------------------------------------------------------------

data Bool : Type where
  false : Bool
  true  : Bool

andB : Bool -> Bool -> Bool
andB true  b = b
andB false _ = false

data Empty : Type where

absurd : {A : Type} -> Empty -> A
absurd ()

Not : Type -> Type
Not A = A -> Empty

data Unit : Type where
  tt : Unit

data Nat : Type where
  zero : Nat
  suc  : Nat -> Nat

{-# BUILTIN NATURAL Nat #-}

record Pair (A B : Type) : Type where
  constructor _,_
  field
    fst : A
    snd : B

open Pair

record Exists (A : Type) (P : A -> Type) : Type where
  constructor ex
  field
    wit : A
    prf : P wit

open Exists

add : Nat -> Nat -> Nat
add zero    b = b
add (suc a) b = suc (add a b)

mul : Nat -> Nat -> Nat
mul zero    _ = zero
mul (suc a) b = add b (mul a b)

addZeroR : (a : Nat) -> add a zero == a
addZeroR zero    = refl
addZeroR (suc a) = cong suc (addZeroR a)

addSucR : (a b : Nat) -> add a (suc b) == suc (add a b)
addSucR zero    _ = refl
addSucR (suc a) b = cong suc (addSucR a b)

addComm : (a b : Nat) -> add a b == add b a
addComm zero    b = sym (addZeroR b)
addComm (suc a) b = cong suc (addComm a b) >> sym (addSucR b a)

addAssoc : (a b c : Nat) -> add (add a b) c == add a (add b c)
addAssoc zero    _ _ = refl
addAssoc (suc a) b c = cong suc (addAssoc a b c)

predN : Nat -> Nat
predN zero    = zero
predN (suc n) = n

predInj : {m n : Nat} -> suc m == suc n -> m == n
predInj = cong predN

sucNeZero : {n : Nat} -> Not (suc n == zero)
sucNeZero p = subst isSuc p tt
  where
    isSuc : Nat -> Type
    isSuc zero    = Empty
    isSuc (suc _) = Unit

addCancelL : (a b c : Nat) -> add a b == add a c -> b == c
addCancelL zero    _ _ p = p
addCancelL (suc a) b c p = addCancelL a b c (predInj p)

addEqZeroR : (a b : Nat) -> add a b == zero -> b == zero
addEqZeroR zero    b p = p
addEqZeroR (suc _) _ p = absurd (sucNeZero p)

mulZeroR : (a : Nat) -> mul a zero == zero
mulZeroR zero    = refl
mulZeroR (suc a) = mulZeroR a

mulOneR : (a : Nat) -> mul a 1 == a
mulOneR zero    = refl
mulOneR (suc a) = cong suc (mulOneR a)

mulSucR : (a b : Nat) -> mul a (suc b) == add a (mul a b)
mulSucR zero    _ = refl
mulSucR (suc a) b =
  cong suc (cong (add b) (mulSucR a b)
  >> sym (addAssoc b a (mul a b))
  >> cong (\ x -> add x (mul a b)) (addComm b a)
  >> addAssoc a b (mul a b))

mulComm : (a b : Nat) -> mul a b == mul b a
mulComm zero    b = sym (mulZeroR b)
mulComm (suc a) b = cong (add b) (mulComm a b) >> sym (mulSucR b a)

mulDistL : (a b c : Nat) -> mul a (add b c) == add (mul a b) (mul a c)
mulDistL zero    _ _ = refl
mulDistL (suc a) b c =
  cong (add (add b c)) (mulDistL a b c)
  >> addAssoc b c (add (mul a b) (mul a c))
  >> cong (add b) (sym (addAssoc c (mul a b) (mul a c))
                  >> cong (\ x -> add x (mul a c)) (addComm c (mul a b))
                  >> addAssoc (mul a b) c (mul a c))
  >> sym (addAssoc b (mul a b) (add c (mul a c)))

mulDistR : (a b c : Nat) -> mul (add a b) c == add (mul a c) (mul b c)
mulDistR a b c =
  mulComm (add a b) c
  >> mulDistL c a b
  >> cong (\ x -> add x (mul c b)) (mulComm c a)
  >> cong (add (mul a c)) (mulComm c b)

mulAssoc : (a b c : Nat) -> mul (mul a b) c == mul a (mul b c)
mulAssoc zero    _ _ = refl
mulAssoc (suc a) b c = mulDistR b (mul a b) c >> cong (add (mul b c)) (mulAssoc a b c)

-- ---------------------------------------------------------------------------
-- 2. Non-Indexed Ordering (100% Cubical-native) and Divisibility
-- ---------------------------------------------------------------------------

_<=_ : Nat -> Nat -> Type
m <= n = Exists Nat (\ k -> add m k == n)

_<_ : Nat -> Nat -> Type
m < n = suc m <= n

geTwoNeOne : {p : Nat} -> 2 <= p -> Not (p == 1)
geTwoNeOne (ex k eq) pEq = sucNeZero (predInj (eq >> pEq))

leAddR : (m n : Nat) -> m <= add m n
leAddR m n = ex n refl

ltNotGeN : (m n : Nat) -> m < n -> n <= m -> Empty
ltNotGeN m n (ex k1 e1) (ex k2 e2) =
  sucNeZero
    (addCancelL m (suc (add k1 k2)) zero
      (addSucR m (add k1 k2)
      >> sym (addAssoc (suc m) k1 k2)
      >> cong (\ x -> add x k2) e1
      >> e2
      >> sym (addZeroR m)))

record Divides (d n : Nat) : Type where
  constructor divBy
  field
    quot  : Nat
    divEq : mul d quot == n

open Divides

dividesZero : (d : Nat) -> Divides d zero
dividesZero d = divBy zero (mulZeroR d)

dividesSelf : (d : Nat) -> Divides d d
dividesSelf d = divBy 1 (mulOneR d)

dividesMulL : (d a b : Nat) -> Divides d a -> Divides d (mul b a)
dividesMulL d a b (divBy q e) =
  divBy (mul b q)
    (sym (mulAssoc d b q)
    >> cong (\ x -> mul x q) (mulComm d b)
    >> mulAssoc b d q
    >> cong (mul b) e)

dividesTrans : (a b c : Nat) -> Divides a b -> Divides b c -> Divides a c
dividesTrans a b c (divBy q1 e1) (divBy q2 e2) =
  divBy (mul q1 q2) (sym (mulAssoc a q1 q2) >> cong (\ x -> mul x q2) e1 >> e2)

dividesAddCancelR : (d a b : Nat) -> Divides d a -> Divides d (add a b) -> Divides d b
dividesAddCancelR zero a b (divBy _ _) (divBy _ e2) =
  divBy zero (sym (addEqZeroR a b (sym e2)))
dividesAddCancelR (suc d) a b (divBy q1 e1) (divBy q2 e2) =
  go q1 q2 (cong (\ x -> add x b) e1 >> sym e2)
  where
    go : (k1 k2 : Nat) -> add (mul (suc d) k1) b == mul (suc d) k2 -> Divides (suc d) b
    go zero k2 eq = divBy k2 (sym eq >> cong (\ x -> add x b) (mulZeroR (suc d)))
    go (suc k1) zero eq = absurd (sucNeZero (eq >> mulZeroR (suc d)))
    go (suc k1) (suc k2) eq =
      go k1 k2 (addCancelL (suc d) (add (mul (suc d) k1) b) (mul (suc d) k2)
        (sym (addAssoc (suc d) (mul (suc d) k1) b)
        >> cong (\ x -> add x b) (sym (mulSucR (suc d) k1))
        >> eq
        >> mulSucR (suc d) k2))

dividesOneEqOne : (d : Nat) -> Divides d 1 -> d == 1
dividesOneEqOne zero    (divBy _ e) = absurd (sucNeZero (sym e))
dividesOneEqOne (suc zero) _ = refl
dividesOneEqOne (suc (suc dd)) (divBy zero e) =
  absurd (sucNeZero (sym e >> mulZeroR (suc (suc dd))))
dividesOneEqOne (suc (suc dd)) (divBy (suc q) e) =
  absurd (sucNeZero (predInj (sym (mulSucR (suc (suc dd)) q) >> e)))

dividesLtEqZero : (r k : Nat) -> k < r -> Divides r k -> k == zero
dividesLtEqZero r k kLt (divBy zero e) = sym e >> mulZeroR r
dividesLtEqZero r k kLt (divBy (suc q) e) =
  absurd (ltNotGeN k r kLt (ex (mul r q) (sym (mulSucR r q) >> e)))

-- ---------------------------------------------------------------------------
-- 3. Coprimality, Dual-Coprime Non-Aliasing, and Bezout Injectivity Mod R
-- ---------------------------------------------------------------------------

Coprime : Nat -> Nat -> Type
Coprime a b = (d : Nat) -> Divides d a -> Divides d b -> d == 1

data BezoutWitness (a b : Nat) : Type where
  bezL : (u v : Nat) -> mul u a == suc (mul v b) -> BezoutWitness a b
  bezR : (u v : Nat) -> mul v b == suc (mul u a) -> BezoutWitness a b

coprimeFromBezout : (a b : Nat) -> BezoutWitness a b -> Coprime a b
coprimeFromBezout a b (bezL u v eq) d da db =
  dividesOneEqOne d
    (dividesAddCancelR d (mul v b) 1
      (dividesMulL d b v db)
      (subst (Divides d) (eq >> addComm 1 (mul v b))
        (dividesMulL d a u da)))
coprimeFromBezout a b (bezR u v eq) d da db =
  dividesOneEqOne d
    (dividesAddCancelR d (mul u a) 1
      (dividesMulL d a u da)
      (subst (Divides d) (eq >> addComm 1 (mul u a))
        (dividesMulL d b v db)))

-- Theorem 1: No period P >= 2 can divide both step1 and step2 when Coprime step1 step2.
-- Holds unconditionally: P need NOT divide span (covers prime, even, power-of-2, Fibonacci ratios).
dualCoprimeNoCommonPeriod :
  (step1 step2 p : Nat) ->
  Coprime step1 step2 ->
  2 <= p ->
  Not (Pair (Divides p step1) (Divides p step2))
dualCoprimeNoCommonPeriod step1 step2 p cop pGe2 (d1 , d2) =
  geTwoNeOne pGe2 (cop p d1 d2)

dualBezoutNoCommonPeriod :
  (step1 step2 p : Nat) ->
  BezoutWitness step1 step2 ->
  2 <= p ->
  Not (Pair (Divides p step1) (Divides p step2))
dualBezoutNoCommonPeriod step1 step2 p bez pGe2 =
  dualCoprimeNoCommonPeriod step1 step2 p (coprimeFromBezout step1 step2 bez) pGe2

-- Theorem 2a: Honest period-division lemma.
-- WHEN record period R divides span and Coprime step span, we have Coprime step R.
coprimeDivisor :
  (step span r : Nat) ->
  Divides r span ->
  Coprime step span ->
  Coprime step r
coprimeDivisor step span r rDivSpan cop d dDivStep dDivR =
  cop d dDivStep (dividesTrans d r span dDivR rDivSpan)

-- Theorem 2b: Euclid's cancellation lemma from Bezout witness:
-- if BezoutWitness step r and r | k * step, then r | k.
euclidCancel :
  (step r k : Nat) ->
  BezoutWitness step r ->
  Divides r (mul k step) ->
  Divides r k
euclidCancel step r k (bezL u v eq) rDivKStep =
  let
    rDivTerm1 : Divides r (mul k (mul u step))
    rDivTerm1 = subst (Divides r)
      (sym (mulAssoc u k step) >> cong (\ x -> mul x step) (mulComm u k) >> mulAssoc k u step)
      (dividesMulL r (mul k step) u rDivKStep)
    termEq : mul k (mul u step) == add (mul k (mul v r)) k
    termEq = cong (mul k) eq >> mulSucR k (mul v r) >> addComm k (mul k (mul v r))
    rDivTerm2 : Divides r (mul k (mul v r))
    rDivTerm2 = dividesMulL r (mul v r) k (dividesMulL r r v (dividesSelf r))
  in
  dividesAddCancelR r (mul k (mul v r)) k rDivTerm2 (subst (Divides r) termEq rDivTerm1)
euclidCancel step r k (bezR u v eq) rDivKStep =
  let
    rDivTerm1 : Divides r (mul k (mul v r))
    rDivTerm1 = dividesMulL r (mul v r) k (dividesMulL r r v (dividesSelf r))
    termEq : mul k (mul v r) == add (mul k (mul u step)) k
    termEq = cong (mul k) eq >> mulSucR k (mul u step) >> addComm k (mul k (mul u step))
    rDivTerm2 : Divides r (mul k (mul u step))
    rDivTerm2 = subst (Divides r)
      (sym (mulAssoc u k step) >> cong (\ x -> mul x step) (mulComm u k) >> mulAssoc k u step)
      (dividesMulL r (mul k step) u rDivKStep)
  in
  dividesAddCancelR r (mul k (mul u step)) k rDivTerm2 (subst (Divides r) termEq rDivTerm1)

-- Theorem 2c: Phase-offset injectivity mod R (full residue coverage):
-- if step * (i + delta) and step * i match mod R with delta < R, then delta == 0.
coprimePhaseInjectiveMod :
  (step r delta : Nat) ->
  BezoutWitness step r ->
  delta < r ->
  Divides r (mul delta step) ->
  delta == zero
coprimePhaseInjectiveMod step r delta bez deltaLt rDivDeltaStep =
  dividesLtEqZero r delta deltaLt (euclidCancel step r delta bez rDivDeltaStep)

-- ---------------------------------------------------------------------------
-- 4. Multi-Byte Window Bounds Safety (no .clamp needed)
-- ---------------------------------------------------------------------------

-- If pos < span and span + w == n, then for every byte offset k < w, pos + k < n.
windowInBounds :
  (pos span w n k : Nat) ->
  pos < span ->
  add span w == n ->
  k < w ->
  add pos k < n
windowInBounds pos span w n k (ex k1 e1) spanEq (ex k2 e2) =
  ex (add k1 (suc k2))
    (cong suc (addAssoc pos k (add k1 (suc k2))
      >> cong (add pos) (sym (addAssoc k k1 (suc k2))
        >> cong (\ x -> add x (suc k2)) (addComm k k1)
        >> addAssoc k1 k (suc k2))
      >> sym (addAssoc pos k1 (add k (suc k2))))
    >> cong (\ x -> add x (add k (suc k2))) e1
    >> cong (add span) (addSucR k k2 >> e2)
    >> spanEq)

-- ---------------------------------------------------------------------------
-- 5. Dual-Half Conjunction Veto & Gate-Independent Lossless Roundtrip
-- ---------------------------------------------------------------------------

dualIncomp : {D : Type} -> (D -> Bool) -> (D -> Bool) -> D -> Bool
dualIncomp h1 h2 d = andB (h1 d) (h2 d)

dualHalfVetoLeft :
  {D : Type} (h1 h2 : D -> Bool) (d : D) ->
  h1 d == false -> dualIncomp h1 h2 d == false
dualHalfVetoLeft h1 h2 d p = cong (\ x -> andB x (h2 d)) p

dualHalfVetoRight :
  {D : Type} (h1 h2 : D -> Bool) (d : D) ->
  h2 d == false -> dualIncomp h1 h2 d == false
dualHalfVetoRight h1 h2 d p with h1 d
... | false = refl
... | true  = p

compressWithGate :
  {D W : Type} -> (D -> Bool) -> (D -> W) -> (D -> W) -> D -> W
compressWithGate g encRaw encBody d with g d
... | true  = encRaw d
... | false = encBody d

decompressWithGateInvariant :
  {D W : Type} ->
  (g : D -> Bool) ->
  (encRaw encBody : D -> W) ->
  (dec : W -> D) ->
  ((d : D) -> dec (encRaw d) == d) ->
  ((d : D) -> dec (encBody d) == d) ->
  (d : D) -> dec (compressWithGate g encRaw encBody d) == d
decompressWithGateInvariant g encRaw encBody dec rawOk bodyOk d with g d
... | true  = rawOk d
... | false = bodyOk d

-- ---------------------------------------------------------------------------
-- 6. Concrete Aliasing Witness (Old Bug) vs Dual-Coprime Knockout
-- ---------------------------------------------------------------------------

-- Old step = n >> 6 on D4_geyser_batch (4096 * 192 = 786432): step = 64 * 192.
oldStepAliases192 : Divides 192 (mul 64 192)
oldStepAliases192 = divBy 64 (mulComm 192 64)

-- Old step = n >> 6 on D3_shreds_batch (2048 * 1228 = 2514944): step = 32 * 1228.
oldStepAliases1228 : Divides 1228 (mul 32 1228)
oldStepAliases1228 = divBy 32 (mulComm 1228 32)

-- Concrete dual-coprime witness: 2*3 = 6 = 1*5 + 1, so no period P >= 2 divides both 3 and 5.
bezout35 : BezoutWitness 3 5
bezout35 = bezL 2 1 refl

knockoutNoCommonPeriod35 :
  (p : Nat) -> 2 <= p -> Not (Pair (Divides p 3) (Divides p 5))
knockoutNoCommonPeriod35 p pGe2 = dualBezoutNoCommonPeriod 3 5 p bezout35 pGe2
