#!/usr/bin/env bash
# Збирає офіційні інструменти AHC (Rust) і генерує входи з фіксованих сідів:
#   data/ahc/<id>/in/    — тестові (сіди 0..9)
#   data/ahc/<id>/tune/  — для налаштування параметрів (сіди 1000..1004)
# Повторний запуск дає ті самі файли (генератори детерміновані за сідом).
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd "$(dirname "$0")"

gen_set() {  # gen_set <id> <dir> <first_seed> <count>
    local id=$1 dir=$2 first=$3 count=$4 tmp
    tmp=$(mktemp -d)
    seq "$first" $((first + count - 1)) > "$tmp/seeds.txt"
    if [ "$id" = ahc001 ]; then  # генератор AHC001 читає сіди зі stdin, решта — з файлу
        (cd "$tmp" && "$OLDPWD/$id/tools/target/release/gen" < seeds.txt > /dev/null)
    else
        (cd "$tmp" && "$OLDPWD/$id/tools/target/release/gen" seeds.txt > /dev/null)
    fi
    rm -rf "$id/$dir" && mkdir -p "$id/$dir"
    # файли називаються за номером рядка в seeds.txt; перейменовуємо за сідом
    local k=0
    for s in $(cat "$tmp/seeds.txt"); do
        cp "$tmp/in/$(printf '%04d' $k).txt" "$id/$dir/$(printf '%04d' "$s").txt"
        k=$((k + 1))
    done
    rm -rf "$tmp"
}

for id in ahc001 ahc006 ahc032 ahc041; do
    (cd "$id/tools" && cargo build --release -q)
    gen_set "$id" in 0 10
    gen_set "$id" tune 1000 5
    echo "$id: $(ls "$id/in" | wc -l) test, $(ls "$id/tune" | wc -l) tune"
done
