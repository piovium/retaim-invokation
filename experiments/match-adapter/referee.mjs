// SPDX-License-Identifier: AGPL-3.0-or-later
// The worker receives seat-visible notifications and requests, never internal state.
import { createInterface } from "node:readline";
import { Game, Notification, RpcRequest, RpcResponse, CURRENT_VERSION, CORE_VERSION } from "@gi-tcg/core";
import getData from "@gi-tcg/data";

if (CURRENT_VERSION !== "v7.3.0" || CORE_VERSION !== "0.23.0") throw Error("unexpected engine");
const input = createInterface({ input: process.stdin })[Symbol.asyncIterator]();
const send = (x) => process.stdout.write(JSON.stringify(x) + "\n");
const encode = (type, x) => Buffer.from(type.encode(x).finish()).toString("base64");
const { seed, decks } = JSON.parse((await input.next()).value);
let rng = seed;
Math.random = () => (rng = (Math.imul(1664525, rng) + 1013904223) >>> 0) / 4294967296;
const game = new Game(Game.createInitialState({ decks, data: getData(), randomSeed: seed, hostWho: 0 }), { errorLevel: "strict" });
const errors = [];
game.onIoError = (e) => errors.push(String(e));
let pending = Promise.resolve();
for (const who of [0, 1]) {
  const io = game.players[who].io;
  io.notify = (n) => send({ notify: encode(Notification, n), who });
  io.rpc = (req) => {
    const next = pending.then(async () => {
      send({ who, request: encode(RpcRequest, req), task: req.request.$case });
      const line = await input.next();
      if (line.done) throw Error("missing response");
      return RpcResponse.decode(Buffer.from(line.value, "base64"));
    });
    pending = next.then(() => {});
    return next;
  };
}
await game.start();
if (errors.length) throw Error(errors.join("; "));
process.stdout.write(JSON.stringify({ winner: game.state.winner ?? null, round: game.state.roundNumber }) + "\n", () => process.exit(0));
