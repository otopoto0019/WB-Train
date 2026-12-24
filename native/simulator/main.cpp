#include "include/api.h"
#include <array>
#include <iostream>
#include <fstream>
#include <sstream>
#include <memory>
#include <stdexcept>

static std::array<int, 40> deck(const char *path) {
    std::ifstream file(path);
    const std::string name(path);
    if (!file && (name == "p1.json" || name == "p2.json" || name == "w_zikkentai.json"))
        file.open("data/decks/" + name);
    if (!file)
        throw std::runtime_error("cannot open deck");
    std::string text((std::istreambuf_iterator<char>(file)), {});
    auto start = text.find('[', text.find("\"cards\"")), end = text.find(']', start);
    if (start == std::string::npos || end == std::string::npos)
        throw std::invalid_argument("missing cards array");
    std::istringstream input(text.substr(start + 1, end - start - 1));
    std::array<int, 40> ids{};
    for (size_t i = 0; i < ids.size(); ++i) {
        char comma;
        if ((i && (!(input >> comma) || comma != ',')) || !(input >> ids[i]))
            throw std::invalid_argument("expected 40 card ids");
    }
    if (!(input >> std::ws).eof())
        throw std::invalid_argument("extra cards");
    return ids;
}
std::string cli_display(WBGame *game);
int main(int argc, char **argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: wb_sim SEED p1.json p2.json < action_indices.txt");
        auto left = deck(argv[2]), right = deck(argv[3]);
        std::unique_ptr<WBGame, decltype(&wb_free)> game(
            wb_create(std::stoull(argv[1]), left.data(), right.data()), wb_free);
        if (!game)
            throw std::runtime_error(wb_error());
        WBFrame frame{};
        for (;;) {
            std::cout << cli_display(game.get()) << std::endl;
            int action;
            if (!(std::cin >> action))
                return std::cin.eof() ? 0 : 1;
            if (action < 0)
                throw std::invalid_argument("invalid action index");
            if (!wb_advance(game.get(), action, &frame))
                throw std::runtime_error(wb_error());
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
