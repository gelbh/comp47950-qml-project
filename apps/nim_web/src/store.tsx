/** Session state shared across pages (the Streamlit `st.session_state` equivalent). */

import { createContext, type Dispatch, type ReactNode, type SetStateAction, useContext, useState } from "react";
import type { ModelBundle } from "./lib/models";
import { defaultSettings, type Game, newGame, type Settings } from "./play/state";

interface Session {
  settings: Settings;
  setSettings: Dispatch<SetStateAction<Settings>>;
  game: Game;
  setGame: Dispatch<SetStateAction<Game>>;
  /** Board on the Problem page. */
  problemState: number[];
  setProblemState: Dispatch<SetStateAction<number[]>>;
  /** Board shared by the Classical features and Encoding pages. */
  encodingState: number[];
  setEncodingState: Dispatch<SetStateAction<number[]>>;
}

const Ctx = createContext<Session | null>(null);

export function SessionProvider({ models, children }: { models: ModelBundle; children: ReactNode }) {
  const [settings, setSettings] = useState(() => defaultSettings(models));
  const [game, setGame] = useState(() => newGame(defaultSettings(models)));
  const [problemState, setProblemState] = useState([1, 3, 5]);
  const [encodingState, setEncodingState] = useState([1, 3, 5]);
  return (
    <Ctx.Provider value={{ settings, setSettings, game, setGame, problemState, setProblemState, encodingState, setEncodingState }}>
      {children}
    </Ctx.Provider>
  );
}

export function useSession(): Session {
  const s = useContext(Ctx);
  if (!s) throw new Error("useSession outside SessionProvider");
  return s;
}
