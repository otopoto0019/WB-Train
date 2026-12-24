#include <pybind11/numpy.h>
#include <array>
#include <cmath>
#include <vector>
#include <unordered_map>
namespace py = pybind11;

static float scale(double x) {
    return static_cast<float>(std::copysign(std::log1p(std::abs(x)), x));
}
static int num(py::handle x) { return py::cast<int>(x); }
static int get(py::handle x, const char* key, int fallback=0) {
    return num(py::getattr(x,key,py::int_(fallback)));
}
struct Slot {
    float extra[8]{}, detail[4]{};
    void put(float* row, int n) const {
        if (n>=10) throw py::value_error("too many targets");
        std::copy_n(extra,8,row+28+8*n);
        std::copy_n(detail,4,row+108+4*n);
    }
};
struct Encoder {
    py::object api = py::module_::import("wb.environment.python_env"), worker = py::module_::import("wb.features.h2.worker");
    py::dict vocab = api.attr("VOCAB"), cards = worker.attr("CARDS");
    py::tuple resources = api.attr("RESOURCES"), fields = api.attr("UNIT_FIELDS");
    py::tuple ops = api.attr("OPS"), zones = api.attr("ZONES"), forms = api.attr("PLAY_FORMS");
    py::object drain = worker.attr("NATIVE_DRAIN"), routes = worker.attr("_target_slots");
    // Only exact int cards have immutable cost and no per-instance modifiers.
    struct PlainCard { int price; Slot slot; };
    mutable std::unordered_map<int, PlainCard> plain;
    int token(int id) const { return id ? num(vocab[py::int_(std::abs(id))]) : 0; }

    Slot slot(py::handle obj, int id, bool attack, int price=-1, int turn=0) const {
        Slot s;
        s.detail[0]=token(id);
        s.detail[1]=scale(std::max(price,0));
        s.detail[2]=scale(get(obj,"atk"));
        s.detail[3]=scale(get(obj,"hp"));
        if (price>=0) {
            s.extra[0]=scale(get(obj,"boosts"));
            s.extra[1]=scale(get(obj,"fused") || PyObject_IsTrue(py::getattr(obj,"materials",py::none()).ptr()));
            s.extra[2]=scale(get(obj,"fusion_turn",-1)==turn || get(obj,"fused_this_turn"));
        } else {
            s.extra[1]=scale(get(obj,"fused"));
        }
        s.extra[3]=scale(1);
        s.extra[4]=scale(attack);
        s.extra[5]=scale(get(obj,"drain") || drain.contains(py::int_(id)));
        if (price>=0) {
            py::tuple stats=cards[py::int_(id)]["stats"];
            s.extra[6]=scale(num(stats[0])+get(obj,"attack_bonus"));
            s.extra[7]=scale(num(stats[1])+get(obj,"health_bonus"));
        }
        return s;
    }

    py::tuple parts(py::object t) const {
        if (vocab.size()>=1024 || resources.size()!=17 || fields.size()!=23 ||
            ops.size()!=10 || forms.size()!=4) throw py::value_error("unsupported H2 layout");
        py::array_t<float> ctx(1140);
        py::tuple actions=t.attr("actions");
        py::array_t<float> rows({static_cast<int>(actions.size()),148});
        std::fill_n(ctx.mutable_data(),ctx.size(),0.f);
        std::fill_n(rows.mutable_data(),rows.size(),0.f);
        float* out=ctx.mutable_data();
        auto add=[&](double x){ *out++=scale(x); };
        auto v=t.attr("observation"), p=v.attr("own"), q=v.attr("other");
        py::list hand=p.attr("hand");
        int turn=get(p,"turn");
        std::array<std::vector<Slot>,7> table;
        std::array<bool,5> attackers{};
        for (py::handle h: actions) {
            py::tuple a=py::reinterpret_borrow<py::tuple>(h);
            if (a[0].equal(ops[7])) attackers.at(num(a[1]))=true;
        }
        add(num(t.attr("player"))); add(num(v.attr("mulligan")));
        for (int side: {0,1}) {
            auto player=side?q:p;
            for (auto name: resources) add(num(player.attr(name)));
            add(py::len(player.attr("deck"))); add(py::len(player.attr("hand")));
            add(int(py::len(player.attr("grave")))+get(player,"bonus_shadows")-get(player,"spent_shadows"));
            py::list board=player.attr("board"), amulets=player.attr("amulets");
            auto crests=player.attr("crests");
            if (board.size()>5 || amulets.size()>5 || py::len(crests)>5)
                throw py::value_error("zone exceeds H2 limit");
            for (auto u:board) {
                int id=get(u,"id");
                add(token(id)); add(id<0);
                for (auto key:fields) add(num(u.attr(key)));
                auto& group=table[1+side];
                group.push_back(slot(u,id,!side && attackers.at(group.size())));
            }
            out+=25*(5-board.size());
            for (auto a:amulets) {
                int id=get(a,"id");
                add(token(id)); add(get(a,"count")); add(get(a,"used")); add(get(a,"stage"));
                table[3+side].push_back(slot(py::none(),id,false));
            }
            out+=4*(5-amulets.size());
            for (auto c:crests) {
                add(token(num(c))); add(num(player.attr("counts").attr("get")(c,-1)));
            }
            out+=2*(5-py::len(crests));
        }
        table[5].push_back(slot(q,0,false));
        table[6].emplace_back();
        if (hand.size()>9) throw py::value_error("hand exceeds H2 limit");
        for (auto c:hand) {
            if (PyLong_CheckExact(c.ptr())) {
                int id=num(c);
                auto it=plain.find(id);
                if (it==plain.end()) {
                    int price=num(worker.attr("cost")(c));
                    it=plain.emplace(id,PlainCard{price,slot(c,id,false,price,turn)}).first;
                }
                add(it->second.slot.detail[0]); add(it->second.price);
                out+=5;
                table[0].push_back(it->second.slot);
                continue;
            }
            int price=num(worker.attr("cost")(c));
            add(token(num(c))); add(price); add(get(c,"boosts"));
            add(get(c,"attack_bonus")); add(get(c,"health_bonus"));
            add(PyObject_IsTrue(py::getattr(c,"materials",py::none()).ptr()));
            add(get(c,"fusion_turn",-1)==turn);
            table[0].push_back(slot(c,num(c),false,price,turn));
        }
        out+=7*(9-hand.size());
        py::tuple past=v.attr("past");
        for (auto play:past) {
            int index=token(num(play[py::int_(1)]));
            if (index>=625) throw py::value_error("non-playable effect in history");
            ++out[index];
        }
        for (int i=0;i<625;++i) if (out[i]) out[i]=scale(out[i]);
        out+=625;
        for (int i=0;i<4 && i<int(past.size());++i) {
            py::tuple play=past[past.size()-1-i];
            for (int k:{0,1}) {
                int id=token(num(play[k]));
                for (int b=0;b<10;++b) *out++=(id>>b)&1;
            }
            out[num(forms.attr("index")(play[2]))]=1; out+=4;
            add(num(play[3]));
        }
        for (size_t i=0;i<actions.size();++i) {
            py::tuple a=actions[i];
            if (a.size()>10) throw py::value_error("too many arguments");
            float* row=rows.mutable_data(i,0);
            int op=num(ops.attr("index")(a[0]));
            row[op]=1;
            for (size_t k=1;k<a.size();++k) {
                float* dest=row+10+2*(k-1);
                if (py::isinstance<py::tuple>(a[k])) {
                    py::tuple ref=a[k];
                    dest[0]=scale(2+num(zones.attr("index")(ref[0])));
                    dest[1]=scale(num(ref[1]));
                } else {
                    dest[0]=scale(1); dest[1]=scale(num(a[k]));
                }
            }
            if (a.size()==1) continue;
            if (op==0 || op==5) {
                for (size_t k=1;k<a.size();++k) table[0].at(num(a[k])).put(row,op==0?k:k-1);
                continue;
            }
            int j=num(a[1]), zone=(op==3 || op==4)?0:op==6?3:1;
            Slot src=table[zone].at(j);
            if (op==4) {
                int form=num(worker.attr("ALTERNATE")[hand[j]]);
                src=slot(hand[j],form,false,num(cards[py::int_(form)]["cost"]),turn);
            }
            src.put(row,0);
            if (op==7) {
                int target=num(a[2]);
                (target<0 ? table[5][0] : table[2].at(target)).put(row,1);
            } else if (a.size()>2) {
                int id=zone==0?num(hand[j]):get(p.attr(zone==1?"board":"amulets")[py::int_(j)],"id");
                int n=1;
                for (auto ref:routes(a,id,table[1].size(),table[2].size())) {
                    py::tuple r=py::reinterpret_borrow<py::tuple>(ref);
                    table.at(num(r[0])).at(num(r[1])).put(row,n++);
                }
            }
        }
        return py::make_tuple(ctx,rows);
    }
};
PYBIND11_MODULE(_wb_features,m) {
    m.def("parts",[encoder=Encoder()](py::object t){return encoder.parts(t);});
}
