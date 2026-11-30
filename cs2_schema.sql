-- CS2 — referência do esquema (SQLite). Quem cria as tabelas é o cs2_pipeline.py;
-- tests/test_pipeline.py falha se este arquivo divergir dele.

CREATE TABLE IF NOT EXISTS matches (
    id INTEGER NOT NULL,
    demo_file TEXT NOT NULL,
    map_name TEXT,
    server_name TEXT,
    processed_at TEXT,
    tick_count INTEGER,
    round_count INTEGER,
    duration_secs FLOAT,
    tick_rate INTEGER,
    PRIMARY KEY (id),
    UNIQUE (demo_file)
);

CREATE TABLE IF NOT EXISTS players (
    steam_id TEXT NOT NULL,
    last_known_name TEXT,
    first_seen_at TEXT,
    last_seen_at TEXT,
    PRIMARY KEY (steam_id)
);

CREATE TABLE IF NOT EXISTS match_players (
    match_id INTEGER NOT NULL,
    steam_id TEXT NOT NULL,
    team_label TEXT,
    team_name TEXT,
    PRIMARY KEY (match_id, steam_id),
    FOREIGN KEY(match_id) REFERENCES matches (id) ON DELETE CASCADE,
    FOREIGN KEY(steam_id) REFERENCES players (steam_id)
);

CREATE TABLE IF NOT EXISTS rounds (
    id INTEGER NOT NULL,
    match_id INTEGER NOT NULL,
    round_num INTEGER,
    tick_start INTEGER,
    tick_freeze_end INTEGER,
    tick_round_end INTEGER,
    tick_end INTEGER,
    winner_team TEXT,
    winner_team_name TEXT,
    t_team_name TEXT,
    ct_team_name TEXT,
    win_reason INTEGER,
    win_reason_label TEXT,
    t_score INTEGER,
    ct_score INTEGER,
    PRIMARY KEY (id),
    UNIQUE (match_id, round_num),
    FOREIGN KEY(match_id) REFERENCES matches (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS kills (
    id INTEGER NOT NULL,
    match_id INTEGER NOT NULL,
    round_id INTEGER,
    tick INTEGER,
    round_num INTEGER,
    attacker_steam_id TEXT,
    attacker_name TEXT,
    attacker_team TEXT,
    attacker_x FLOAT,
    attacker_y FLOAT,
    attacker_z FLOAT,
    victim_steam_id TEXT,
    victim_name TEXT,
    victim_team TEXT,
    victim_x FLOAT,
    victim_y FLOAT,
    victim_z FLOAT,
    assister_steam_id TEXT,
    assister_name TEXT,
    weapon TEXT,
    headshot INTEGER,
    penetrated INTEGER,
    noscope INTEGER,
    thrusmoke INTEGER,
    distance FLOAT,
    bomb_planted INTEGER,
    PRIMARY KEY (id),
    FOREIGN KEY(match_id) REFERENCES matches (id) ON DELETE CASCADE,
    FOREIGN KEY(round_id) REFERENCES rounds (id)
);

CREATE TABLE IF NOT EXISTS grenades (
    id INTEGER NOT NULL,
    match_id INTEGER NOT NULL,
    round_id INTEGER,
    tick INTEGER,
    round_num INTEGER,
    thrower_steam_id TEXT,
    thrower_name TEXT,
    thrower_team TEXT,
    grenade_type TEXT,
    det_x FLOAT,
    det_y FLOAT,
    det_z FLOAT,
    duration_ticks INTEGER,
    players_flashed INTEGER,
    PRIMARY KEY (id),
    FOREIGN KEY(match_id) REFERENCES matches (id) ON DELETE CASCADE,
    FOREIGN KEY(round_id) REFERENCES rounds (id)
);

CREATE TABLE IF NOT EXISTS economy (
    id INTEGER NOT NULL,
    match_id INTEGER NOT NULL,
    round_id INTEGER,
    steam_id TEXT,
    round_num INTEGER,
    team_label TEXT,
    money_start INTEGER,
    equip_start INTEGER,
    equip_value INTEGER,
    money_spent INTEGER,
    buy_type TEXT,
    has_rifle INTEGER,
    has_awp INTEGER,
    has_armor INTEGER,
    has_helmet INTEGER,
    has_defuser INTEGER,
    PRIMARY KEY (id),
    UNIQUE (match_id, steam_id, round_num),
    FOREIGN KEY(match_id) REFERENCES matches (id) ON DELETE CASCADE,
    FOREIGN KEY(round_id) REFERENCES rounds (id)
);

CREATE TABLE IF NOT EXISTS player_ticks (
    id INTEGER NOT NULL,
    match_id INTEGER NOT NULL,
    round_id INTEGER,
    steam_id TEXT,
    tick INTEGER,
    round_num SMALLINT,
    pos_x FLOAT,
    pos_y FLOAT,
    pos_z FLOAT,
    view_yaw FLOAT,
    view_pitch FLOAT,
    hp INTEGER,
    armor INTEGER,
    alive INTEGER,
    team INTEGER,
    team_label TEXT,
    weapon TEXT,
    helmet INTEGER,
    defuser INTEGER,
    vel_x FLOAT,
    vel_y FLOAT,
    vel_z FLOAT,
    speed FLOAT,
    crouching INTEGER,
    in_crouch INTEGER,
    scoped INTEGER,
    spotted INTEGER,
    flash_duration FLOAT,
    money INTEGER,
    PRIMARY KEY (id),
    FOREIGN KEY(match_id) REFERENCES matches (id) ON DELETE CASCADE,
    FOREIGN KEY(round_id) REFERENCES rounds (id)
);

CREATE INDEX IF NOT EXISTS idx_kills_match       ON kills         (match_id);
CREATE INDEX IF NOT EXISTS idx_kills_round       ON kills         (match_id, round_num);
CREATE INDEX IF NOT EXISTS idx_kills_attacker    ON kills         (attacker_steam_id);
CREATE INDEX IF NOT EXISTS idx_kills_victim      ON kills         (victim_steam_id);
CREATE INDEX IF NOT EXISTS idx_grenades_match    ON grenades      (match_id, round_num);
CREATE INDEX IF NOT EXISTS idx_grenades_type     ON grenades      (match_id, grenade_type);
CREATE INDEX IF NOT EXISTS idx_ticks_match       ON player_ticks  (match_id, steam_id);
CREATE INDEX IF NOT EXISTS idx_ticks_round       ON player_ticks  (match_id, round_num);
CREATE INDEX IF NOT EXISTS idx_ticks_tick        ON player_ticks  (match_id, tick);
CREATE INDEX IF NOT EXISTS idx_econ_match        ON economy       (match_id, round_num);
CREATE INDEX IF NOT EXISTS idx_econ_player       ON economy       (steam_id);
CREATE INDEX IF NOT EXISTS idx_rounds_match      ON rounds        (match_id);

-- =============================================================================
-- VIEWS ANALÍTICAS
-- =============================================================================

-- Kills enriquecidas com mapa e round
CREATE VIEW IF NOT EXISTS v_kills AS
SELECT
    k.*,
    m.map_name,
    m.demo_file,
    r.winner_team,
    r.winner_team_name,
    r.win_reason_label
FROM kills k
JOIN matches m ON k.match_id = m.id
LEFT JOIN rounds r ON k.round_id = r.id;

-- Economia por partida com nomes de jogadores
CREATE VIEW IF NOT EXISTS v_economy AS
SELECT
    e.*,
    p.last_known_name AS player_name,
    m.map_name,
    m.demo_file
FROM economy e
JOIN players p ON e.steam_id = p.steam_id
JOIN matches m ON e.match_id = m.id;

-- Posicionamento enriquecido
CREATE VIEW IF NOT EXISTS v_player_ticks AS
SELECT
    pt.*,
    p.last_known_name AS player_name,
    m.map_name,
    m.demo_file
FROM player_ticks pt
JOIN players p ON pt.steam_id = p.steam_id
JOIN matches m ON pt.match_id = m.id;
