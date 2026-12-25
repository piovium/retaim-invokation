// SPDX-License-Identifier: AGPL-3.0-or-later
//! Seat-local V7 protocol and batched counterfactual rollout bridge.
use numpy::IntoPyArray;
use prost::Message;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};
use retaim_core::{
    REGISTRY_V2 as REG,
    action::Action,
    encoder::encode_actor_features,
    rng::MinStdRng,
    v2::{game::GameV2, state::WaitingV2},
};
use retaim_proto::{
    action_map::rl_index_to_pb_response, client::DeckPayload, pb, session::ShadowSession,
};
use retaim_search::{OppDeckEvidence, search_nn::sample_adaptation_world};

fn decode<T: Message + Default>(raw: &[u8]) -> PyResult<T> {
    T::decode(raw).map_err(|err| PyValueError::new_err(err.to_string()))
}

fn mask(bits: u128) -> [f32; 122] {
    std::array::from_fn(|i| ((bits >> i) & 1) as f32)
}

#[pyclass]
struct Seat {
    who: usize,
    session: ShadowSession,
    state: Option<pb::State>,
}

#[pymethods]
impl Seat {
    #[new]
    fn new(who: usize, characters: Vec<u32>, cards: Vec<u32>) -> PyResult<Self> {
        if who > 1 || characters.len() != 3 || cards.len() != 30 {
            return Err(PyValueError::new_err("invalid seat or deck"));
        }
        Ok(Self {
            who,
            session: ShadowSession::new(who, Some(DeckPayload { characters, cards })),
            state: None,
        })
    }

    fn notify(&mut self, raw: &[u8]) -> PyResult<()> {
        let n: pb::Notification = decode(raw)?;
        self.session.observe_notification(&n, self.who);
        self.state = n.state;
        Ok(())
    }

    fn respond(&mut self, raw: &[u8], policy: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
        let req: pb::Request = decode(raw)?;
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("missing state"))?;
        let view = self.session.prepare_decision(state, &req);
        if view.shadow_game.is_none() {
            return Err(PyValueError::new_err("no shadow"));
        }
        let py = policy.py();
        let idx: usize = policy
            .call1((
                view.actor_obs.to_vec().into_pyarray(py),
                view.token_ids.to_vec().into_pyarray(py),
                view.char_equip_ids.to_vec().into_pyarray(py),
                mask(view.mask_bits).to_vec().into_pyarray(py),
            ))?
            .extract()?;
        if !view.mask_bool.get(idx).copied().unwrap_or(false) {
            return Err(PyValueError::new_err("illegal response"));
        }
        self.session.observe_own_response(state, &req, idx);
        Ok(rl_index_to_pb_response(state, self.who, &req, idx).encode_to_vec())
    }

    fn worlds(&self, seed: u32, count: usize) -> Option<Batch> {
        let state = self.state.as_ref()?;
        let me = self.who as u8;
        if state.current_turn != i32::from(me ^ 1)
            || state.phase != pb::PhaseType::Action as i32
            || !(1..=128).contains(&count)
        {
            return None;
        }
        let mut g = self
            .session
            .build_shadow_game(state, self.who, None, None, true)?;
        g.state.waiting = WaitingV2::Action { who: me ^ 1 };
        let (seen_initial_counts, hidden_initial_removed) = self.session.opp_seen_initial_counts();
        let evidence = OppDeckEvidence {
            seen_initial_counts,
            hidden_initial_removed,
            known_hand_slots: self.session.opp_known_hand_slots(state),
            min_known_dice: self.session.opp_min_known_dice(state),
            legend_hint: self.session.opp_legend_hint(state),
        };
        let mut rng = MinStdRng::new(seed);
        let mut games = Vec::with_capacity(count);
        for _ in 0..count {
            games.push(sample_adaptation_world(&REG, &g, me, &evidence, &mut rng));
        }
        Some(Batch { me, games })
    }
}

#[pyclass]
struct Batch {
    me: u8,
    games: Vec<GameV2>,
}

#[pymethods]
impl Batch {
    // Stable world indices survive compaction when trajectories finish at different times.
    fn observe<'py>(&self, py: Python<'py>, forecast: bool) -> PyResult<Bound<'py, PyTuple>> {
        let (mut live, mut roots, mut scores) = (vec![], vec![], vec![]);
        let (mut o, mut t, mut e, mut m) = (vec![], vec![], vec![], vec![]);
        for (i, g) in self.games.iter().enumerate() {
            if g.state.is_terminal() {
                let score = if g.state.winner == self.me {
                    1
                } else if g.state.winner == (self.me ^ 1) {
                    -1
                } else {
                    0
                };
                scores.push((i, score));
                continue;
            }
            let bits = g.legal_action_bits(&REG);
            if bits == 0 {
                return Err(PyValueError::new_err("nonterminal world without actions"));
            }
            if forecast
                && matches!(g.state.waiting,WaitingV2::Action{who} if who==self.me)
                && bits.count_ones() > 1
            {
                roots.push(i);
                continue;
            }
            live.push(i);
            let (mut obs, mut tok, mut eq) = ([0.; 2436], [0; 96], [0; 24]);
            encode_actor_features(
                &REG,
                &g.state,
                g.history.as_slice(),
                bits,
                &mut obs,
                &mut tok,
                &mut eq,
            );
            o.extend(obs);
            t.extend(tok);
            e.extend(eq);
            m.extend(mask(bits));
        }
        (
            live,
            roots,
            scores,
            o.into_pyarray(py),
            t.into_pyarray(py),
            e.into_pyarray(py),
            m.into_pyarray(py),
        )
            .into_pyobject(py)
    }

    fn step(&mut self, indices: Vec<usize>, actions: Vec<usize>) -> PyResult<()> {
        if indices.len() != actions.len() {
            return Err(PyValueError::new_err("inconsistent step lengths"));
        }
        for (i, a) in indices.into_iter().zip(actions) {
            let g = self
                .games
                .get_mut(i)
                .ok_or_else(|| PyValueError::new_err("bad world"))?;
            advance(g, a)?;
        }
        Ok(())
    }

    fn fork(&self, indices: Vec<usize>, actions: Vec<usize>) -> PyResult<Self> {
        if indices.len() != actions.len() || indices.len() > 512 {
            return Err(PyValueError::new_err("invalid batch"));
        }
        let mut games = Vec::with_capacity(indices.len());
        for (i, a) in indices.into_iter().zip(actions) {
            let mut g = *self
                .games
                .get(i)
                .ok_or_else(|| PyValueError::new_err("bad root"))?;
            if !matches!(g.state.waiting,WaitingV2::Action{who} if who==self.me) {
                return Err(PyValueError::new_err("wrong actor"));
            }
            advance(&mut g, a)?;
            games.push(g);
        }
        Ok(Self { me: self.me, games })
    }
}

fn advance(g: &mut GameV2, a: usize) -> PyResult<()> {
    if a >= 122 || g.legal_action_bits(&REG) & (1u128 << a) == 0 {
        return Err(PyValueError::new_err("illegal simulated action"));
    }
    let action = Action::from_index(a, g.state.waiting.is_choose_active())
        .ok_or_else(|| PyValueError::new_err("bad action"))?;
    g.step_rl(&REG, action);
    Ok(())
}

#[pymodule]
fn _match_adapter(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Seat>()?;
    m.add_class::<Batch>()
}
