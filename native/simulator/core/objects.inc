// Fixed layouts for persistent simulation records. Rules also use computed
// attribute names (silence, copy, random buffs), so generate the accessors
// and the list of copyable fields from the same declarations.
using OptionalInt = std::optional<int>;
inline V box(const OptionalInt &v) { return v ? V(*v) : V(); }
template <class T> V box(const T &v) { return V(v); }
inline void store(int &dst, V v) { dst = v.number(); }
inline void store(OptionalInt &dst, V v) { dst = v.number(); }
inline void store(bool &dst, V v) { dst = bool(v); }
inline void store(V &dst, V v) { dst = v; }
constexpr uint32_t field_id(std::string_view key) {
    uint32_t h = 2166136261u;
    for (unsigned char c : key)
        h = (h ^ c) * 16777619u;
    return h;
}
struct Record : Storage {
    virtual V read(std::string_view key, V fallback, bool required) const = 0;
    virtual void write(std::string_view key, V value) = 0;
    virtual V entries() const = 0;
    virtual std::shared_ptr<Storage> clone() const = 0;
};
#define WB_DECLARE(type, member, key, init) type member = init;
#define WB_READ(type, member, key, init)                                                                \
    case field_id(key):                                                                                 \
        if (name == key) {                                                                              \
            auto v = box(member);                                                                       \
            return v.kind == V::Nil && !required ? fallback : v;                                        \
        }                                                                                               \
        break;
#define WB_WRITE(type, member, key, init)                                                               \
    case field_id(key):                                                                                 \
        if (name == key) {                                                                              \
            store(member, value);                                                                       \
            return;                                                                                     \
        }                                                                                               \
        break;
#define WB_ENTRY(type, member, key, init)                                                               \
    {                                                                                                   \
        auto v = box(member);                                                                           \
        if (v.kind != V::Nil)                                                                           \
            result.append(wb::seq({key, v}));                                                           \
    }
#define WB_RECORD(T, FIELDS)                                                                            \
    struct T final : Record {                                                                           \
        FIELDS(WB_DECLARE)                                                                              \
        V read(std::string_view name, V fallback, bool required) const override {                       \
            switch (field_id(name)) { FIELDS(WB_READ) }                                                 \
            if (required)                                                                               \
                throw std::runtime_error("missing field " + std::string(name));                         \
            return fallback;                                                                            \
        }                                                                                               \
        void write(std::string_view name, V value) override {                                           \
            switch (field_id(name)) { FIELDS(WB_WRITE) }                                                \
            throw std::runtime_error("unknown " #T " field " + std::string(name));                      \
        }                                                                                               \
        V entries() const override {                                                                    \
            V result = wb::seq();                                                                       \
            FIELDS(WB_ENTRY) return result;                                                             \
        }                                                                                               \
        std::shared_ptr<Storage> clone() const override { return std::make_shared<T>(*this); }          \
    };

#define WB_FIELDS(X)                                                                                    \
    X(int, active, "active", {})                                                                        \
    X(V, players, "players", {})                                                                        \
    X(V, winner, "winner", {})                                                                          \
    X(V, last_public_play, "last_public_play", {})                                                      \
    X(V, play_source, "play_source", {})                                                                \
    X(V, new_amulet, "new_amulet", {})
WB_RECORD(GameState, WB_FIELDS)
#undef WB_FIELDS

#define WB_FIELDS(X)                                                                                    \
    X(V, deck, "deck", {})                                                                              \
    X(V, sloth_used, "sloth_used", {})                                                                  \
    X(bool, crest_evolved, "crest_evolved", {})                                                         \
    X(bool, orca_given, "orca_given", {})                                                               \
    X(V, kind, "kind", "player")                                                                        \
    X(V, hand, "hand", wb::seq({}))                                                                     \
    X(V, board, "board", wb::seq({}))                                                                   \
    X(int, max_hp, "max_hp", 20)                                                                        \
    X(int, hp, "hp", 20)                                                                                \
    X(int, combo, "combo", 0)                                                                           \
    X(V, destroyed_followers, "destroyed_followers", wb::seq({}))                                       \
    X(int, inquiry_step, "inquiry_step", 0)                                                             \
    X(V, artifacts, "artifacts", V::make(V::Set))                                                       \
    X(int, bonus_shadows, "bonus_shadows", 0)                                                           \
    X(V, played_costs, "played_costs", V::make(V::Set))                                                 \
    X(int, drakes, "drakes", 0)                                                                         \
    X(V, dead_amulets, "dead_amulets", wb::seq({}))                                                     \
    X(V, faith_cards, "faith_cards", V::make(V::Set))                                                   \
    X(int, faith, "faith", 0)                                                                           \
    X(int, evo_faith, "evo_faith", 0)                                                                   \
    X(int, enhance_faith, "enhance_faith", 0)                                                           \
    X(int, gold_mode, "gold_mode", 0)                                                                   \
    X(int, rally, "rally", 0)                                                                           \
    X(bool, experiment_storm, "experiment_storm", false)                                                \
    X(int, experiments, "experiments", 0)                                                               \
    X(int, spent_shadows, "spent_shadows", 0)                                                           \
    X(V, amulets, "amulets", wb::seq({}))                                                               \
    X(V, counts, "counts", dict({}))                                                                    \
    X(int, maxpp, "maxpp", 0)                                                                           \
    X(V, crests, "crests", wb::seq({}))                                                                 \
    X(V, grave, "grave", wb::seq({}))                                                                   \
    X(int, turn, "turn", 0)                                                                             \
    X(int, pp, "pp", 0)                                                                                 \
    X(int, ep, "ep", 2)                                                                                 \
    X(int, sep, "sep", 2)                                                                               \
    X(bool, extra, "extra", false)                                                                      \
    X(bool, evolved, "evolved", false)                                                                  \
    X(bool, acted, "acted", false)                                                                      \
    X(bool, evidence_acted, "evidence_acted", false)                                                    \
    X(bool, crest_pp, "crest_pp", false)                                                                \
    X(bool, face, "face", false)                                                                        \
    X(bool, last_face, "last_face", false)                                                              \
    X(bool, own_turn, "own_turn", false)                                                                \
    X(bool, damaged, "damaged", {})                                                                     \
    X(bool, attack_healed, "attack_healed", {})                                                         \
    X(bool, alice_used, "alice_used", {})                                                               \
    X(bool, heal_penalty_used, "heal_penalty_used", false)
WB_RECORD(PlayerState, WB_FIELDS)
#undef WB_FIELDS

#define WB_FIELDS(X)                                                                                    \
    X(int, id, "id", {})                                                                                \
    X(int, atk, "atk", {})                                                                              \
    X(int, hp, "hp", {})                                                                                \
    X(int, owner, "owner", {})                                                                          \
    X(int, orca_bonus, "orca_bonus", {})                                                                \
    X(bool, ignore_ward, "ignore_ward", {})                                                             \
    X(bool, blizzard, "blizzard", {})                                                                   \
    X(bool, snowman, "snowman", {})                                                                     \
    X(bool, requires_overflow, "requires_overflow", {})                                                 \
    X(int, gift_step, "gift_step", {})                                                                  \
    X(int, amulet_step, "amulet_step", {})                                                              \
    X(bool, on_evolution, "on_evolution", {})                                                           \
    X(bool, double_attack, "double_attack", {})                                                         \
    X(bool, vanish_at_end, "vanish_at_end", {})                                                         \
    X(V, sloth_used, "sloth_used", {})                                                                  \
    X(V, on_buff, "on_buff", {})                                                                        \
    X(V, buff_turn, "buff_turn", {})                                                                    \
    X(V, kind, "kind", "unit")                                                                          \
    X(bool, granted_ward, "granted_ward", false)                                                        \
    X(bool, hidden, "hidden", false)                                                                    \
    X(bool, storm, "storm", false)                                                                      \
    X(int, attacks, "attacks", 0)                                                                       \
    X(bool, last_words, "last_words", true)                                                             \
    X(bool, bane, "bane", false)                                                                        \
    X(bool, lost_ward, "lost_ward", false)                                                              \
    X(bool, aura, "aura", false)                                                                        \
    X(bool, intimidate, "intimidate", false)                                                            \
    X(bool, spell_used, "spell_used", false)                                                            \
    X(int, attack_limit, "attack_limit", 1)                                                             \
    X(bool, fused, "fused", false)                                                                      \
    X(int, turn_bonus, "turn_bonus", 0)                                                                 \
    X(bool, barrier, "barrier", false)                                                                  \
    X(bool, attack_locked, "attack_locked", false)                                                      \
    X(int, revivals, "revivals", 0)                                                                     \
    X(bool, rush, "rush", false)                                                                        \
    X(bool, drain, "drain", false)                                                                      \
    X(bool, fresh, "fresh", true)                                                                       \
    X(bool, spent, "spent", false)                                                                      \
    X(int, evo, "evo", 0)
WB_RECORD(UnitState, WB_FIELDS)
#undef WB_FIELDS

#define WB_FIELDS(X)                                                                                    \
    X(int, id, "id", {})                                                                                \
    X(V, count, "count", {})                                                                            \
    X(V, kind, "kind", "amulet")                                                                        \
    X(bool, used, "used", false)                                                                        \
    X(int, stage, "stage", 0)
WB_RECORD(AmuletState, WB_FIELDS)
#undef WB_FIELDS

#define WB_FIELDS(X)                                                                                    \
    X(OptionalInt, snowman, "snowman", {})                                                              \
    X(OptionalInt, barrier, "barrier", {})                                                              \
    X(OptionalInt, boosts, "boosts", {})                                                                \
    X(OptionalInt, attack_bonus, "attack_bonus", {})                                                    \
    X(OptionalInt, health_bonus, "health_bonus", {})                                                    \
    X(OptionalInt, discount, "discount", {})                                                            \
    X(OptionalInt, temporary, "temporary", {})                                                          \
    X(OptionalInt, storm, "storm", {})                                                                  \
    X(OptionalInt, rush, "rush", {})                                                                    \
    X(OptionalInt, bane, "bane", {})                                                                    \
    X(OptionalInt, granted_ward, "granted_ward", {})                                                    \
    X(OptionalInt, no_last_words, "no_last_words", {})                                                  \
    X(OptionalInt, fusion_turn, "fusion_turn", {})                                                      \
    X(V, materials, "materials", {})
WB_RECORD(HandState, WB_FIELDS)
#undef WB_FIELDS

#define WB_FIELDS(X)                                                                                    \
    X(int, id, "id", {})                                                                                \
    X(int, cost, "cost", {})                                                                            \
    X(V, stats, "stats", {})                                                                            \
    X(V, leader, "class", {})                                                                           \
    X(V, type, "type", {})                                                                              \
    X(V, abilities, "abilities", {})                                                                    \
    X(V, traits, "traits", {})                                                                          \
    X(V, lines, "lines", {})
WB_RECORD(CardInfoState, WB_FIELDS)
#undef WB_FIELDS

#define WB_FIELDS(X)                                                                                    \
    X(int, card_id, "card_id", {})                                                                      \
    X(int, played_id, "played_id", {})                                                                  \
    X(int, paid_pp, "paid_pp", {})                                                                      \
    X(V, form, "form", {})
WB_RECORD(PlayState, WB_FIELDS)
#undef WB_FIELDS

#undef WB_DECLARE
#undef WB_READ
#undef WB_WRITE
#undef WB_ENTRY
#undef WB_RECORD
template <class T> V record(V::Kind kind = V::Object) {
    V v;
    v.kind = kind;
    v.data = std::make_shared<T>();
    return v;
}
inline V new_player() { return record<PlayerState>(); }
inline V new_unit() { return record<UnitState>(); }
inline V new_amulet() { return record<AmuletState>(); }
