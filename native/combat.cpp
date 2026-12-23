#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;

static bool flag(py::handle obj, const char* key) {
    return PyObject_IsTrue(obj.attr(key).ptr());
}
static int number(py::handle obj, const char* key) {
    return py::cast<int>(obj.attr(key));
}
static bool ability(py::dict cards, py::handle unit, const char* text) {
    return cards[unit.attr("id")]["abilities"].attr("splitlines")().contains(py::str(text));
}

static void append_moves(py::object game, py::object p, py::object q,
                         py::list selectable, py::list out, py::dict cards) {
    std::vector<int> visible, guards;
    py::list enemy=q.attr("board"), own=p.attr("board");
    for (size_t k=0;k<enemy.size();++k) {
        auto v=enemy[k];
        if (flag(v,"hidden") || flag(v,"intimidate") || ability(cards,v,"【威圧】")) continue;
        visible.push_back(k);
        if (flag(v,"granted_ward") || (!flag(v,"lost_ward") && ability(cards,v,"【守護】")))
            guards.push_back(k);
    }
    int turn=number(p,"turn")+number(game,"active");
    for (size_t j=0;j<own.size();++j) {
        auto u=own[j];
        if (!flag(p,"evolved") && !flag(u,"evo")) {
            auto evolve=[&](const char* op) {
                out.attr("extend")(game.attr("evolution_moves")(op,j,u,p,selectable));
            };
            if (flag(p,"ep") && turn>=5) evolve("evo");
            if (flag(p,"sep") && turn>=7) evolve("super");
        }
        int id=number(u,"id");
        if (flag(u,"spent") || flag(u,"attack_locked") || id==10523110 || id==11064120)
            continue;
        bool blocked=!guards.empty() && id!=10851110 && id!=10944110;
        bool face=!flag(u,"fresh") || flag(u,"storm") || ability(cards,u,"【疾走】");
        if (face || flag(u,"evo") || flag(u,"rush") || ability(cards,u,"【突進】")) {
            for (int k: blocked ? guards : visible) out.append(py::make_tuple("attack",j,k));
        }
        if (!blocked && face) out.append(py::make_tuple("attack",j,-1));
    }
}

// Trigger callbacks can change board membership. Keep strong references throughout.
static void resolve(py::object game, py::object p, py::object q, py::object u,
                    py::object v, py::dict cards) {
    bool drain=flag(u,"drain") || ability(cards,u,"【ドレイン】");
    if (v.is_none()) {
        q.attr("hp")=number(q,"hp")-number(u,"atk");
        if (drain) p.attr("heal")(u.attr("atk"));
        return;
    }
    auto dealt=v.attr("damage")(u.attr("atk"));
    if (number(u,"evo")!=2) u.attr("damage")(v.attr("atk"));
    if (drain) p.attr("heal")(dealt);
    if (flag(u,"bane") || ability(cards,u,"【必殺】")) v.attr("destroy")();
    if (flag(v,"bane") || ability(cards,v,"【必殺】")) u.attr("destroy")();
    if (number(u,"evo")==2 && number(v,"hp")<=0) q.attr("hp")=number(q,"hp")-1;
    game.attr("deaths")(p,q);
}

PYBIND11_MODULE(_wb_combat,m) {
    m.def("append_moves",&append_moves);
    m.def("resolve",&resolve);
}
