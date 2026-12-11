#!/usr/bin/env bash
# Resumable driver for the v2 study on SHD. Safe to re-run after a restart.
#   bash scripts/shd_driver.sh   (from the repo root; SHD files in $SHD_DIR)
set -u
cd "$(dirname "$0")/.."
SHD_DIR=${SHD_DIR:-data/shd}
export V2_DATA=${V2_DATA:-data/shd_all.h5} V2_RUN=${V2_RUN:-runs/shd_v2}
# SHD needs slower neurons than FSDD (chosen on validation, fold 0, 10 epochs)
TRAIN_ARGS=${TRAIN_ARGS:---tau-mem 0.05 --tau-syn 0.02}
R=$V2_RUN; mkdir -p $R/logs $R/tune $R/test
[ -f $V2_DATA ] || python -m ftsnn.study build-shd --train $SHD_DIR/shd_train.h5 --test $SHD_DIR/shd_test.h5 --out $V2_DATA
for k in 0 1 2 3 4; do
  [ -f $R/std_f$k/model.pt ]  || echo "python -m ftsnn.study train --data $V2_DATA --out $R --fold $k $TRAIN_ARGS >> $R/logs/train_${k}_0.log 2>&1"
  [ -f $R/drop_f$k/model.pt ] || echo "python -m ftsnn.study train --data $V2_DATA --out $R --fold $k --dropout 0.3 $TRAIN_ARGS >> $R/logs/train_${k}_0.3.log 2>&1"
done | xargs -P4 -I{} sh -c "{}"
[ -f $R/tune.done ] || { python scripts/v2_jobs.py tune | xargs -P4 -I{} sh -c "{}" && touch $R/tune.done; }
[ -f $R/hp.json ] || python scripts/v2_jobs.py pick > $R/logs/pick.log
[ -f $R/test.done ] || { python scripts/v2_jobs.py test | xargs -P4 -I{} sh -c "{}" && touch $R/test.done; }
V2_SHARED_TEST=1 python -m ftsnn.stats2 $R/test $R/report > $R/logs/stats.log 2>&1 && touch $R/all.done
