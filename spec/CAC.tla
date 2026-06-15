---------------------------- MODULE CAC ----------------------------
(***************************************************************************)
(* Formal model of the Conditional Atomic Commit (CAC) used by the        *)
(* stochastic-cc coordination layer.                                       *)
(*                                                                         *)
(* Each agent acts in two steps that may be interleaved with any other     *)
(* agent's steps, modelling the Time-of-Check-to-Time-of-Use window that   *)
(* opens while an agent "thinks" (the expensive oracle call):              *)
(*                                                                         *)
(*   Perceive(a) : snapshot the versions of the agent's cell and a chosen  *)
(*                 adjacent target.                                         *)
(*   Commit(a)   : atomically validate the snapshot is still current AND   *)
(*                 the target is empty; if so, move; otherwise abort.       *)
(*                                                                         *)
(* The safety theorem is that NoCollision/AllPresent hold under EVERY       *)
(* interleaving. The companion exhaustive checker (src/stochastic_cc/      *)
(* verify.py) checks the same invariants without a JVM, and additionally   *)
(* shows that dropping the atomic re-check (a naive check-then-act) yields  *)
(* a counterexample.                                                        *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS Agents,   \* set of agents,            e.g. {"A","B"}
          Cells,    \* set of cells
          Nbr,      \* Nbr[c] : set of cells adjacent to c
          MaxVer,   \* version cap, keeps the state space finite for TLC
          None      \* sentinel value for "empty"

VARIABLES occ,      \* occ  \in [Cells  -> Agents \cup {None}]
          ver,      \* ver  \in [Cells  -> 0..MaxVer]
          pend      \* pend \in [Agents -> {None} \cup [tgt:Cells, ov:Nat, tv:Nat]]

vars == <<occ, ver, pend>>

Loc(a) == CHOOSE c \in Cells : occ[c] = a

TypeOK ==
  /\ occ  \in [Cells  -> Agents \cup {None}]
  /\ ver  \in [Cells  -> 0..MaxVer]
  /\ pend \in [Agents -> {None} \cup [tgt: Cells, ov: 0..MaxVer, tv: 0..MaxVer]]

Init ==
  /\ occ \in [Cells -> Agents \cup {None}]
  /\ \A a \in Agents : Cardinality({c \in Cells : occ[c] = a}) = 1
  /\ ver  = [c \in Cells |-> 0]
  /\ pend = [a \in Agents |-> None]

Perceive(a) ==
  /\ pend[a] = None
  /\ \E t \in Nbr[Loc(a)] :
        pend' = [pend EXCEPT ![a] = [tgt |-> t, ov |-> ver[Loc(a)], tv |-> ver[t]]]
  /\ UNCHANGED <<occ, ver>>

Commit(a) ==
  /\ pend[a] # None
  /\ LET l     == Loc(a)
         t     == pend[a].tgt
         valid == ver[l] = pend[a].ov /\ ver[t] = pend[a].tv  \* read-set unchanged
         empty == occ[t] = None                                \* precondition, re-checked NOW
     IN IF valid /\ empty /\ ver[l] < MaxVer /\ ver[t] < MaxVer
        THEN /\ occ'  = [occ EXCEPT ![l] = None, ![t] = a]
             /\ ver'  = [ver EXCEPT ![l] = @ + 1, ![t] = @ + 1]
             /\ pend' = [pend EXCEPT ![a] = None]
        ELSE /\ pend' = [pend EXCEPT ![a] = None]              \* abort: drop the intent
             /\ UNCHANGED <<occ, ver>>

Next == \E a \in Agents : Perceive(a) \/ Commit(a)
Spec == Init /\ [][Next]_vars

(***************************************************************************)
(* Safety invariants                                                       *)
(***************************************************************************)
NoCollision == \A a, b \in Agents : (a # b) => (Loc(a) # Loc(b))
AllPresent  == \A a \in Agents : \E c \in Cells : occ[c] = a
Safe        == TypeOK /\ AllPresent /\ NoCollision
====================================================================
