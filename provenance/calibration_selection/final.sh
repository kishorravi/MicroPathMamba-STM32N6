cd /home/user/MicroPathMamba-STM32N6
for mt in mobilenetv3_s:pct999 mobilenetv4_s:pct999 repvit_m0_9:pct999 mobileone_s0:pct9999 fastvit_t8:pct9999; do m=${mt%%:*}; t=${mt##*:}
 cp /tmp/q/${m}_sel_${t}.onnx deploy/${m}_int8_best.onnx
 echo "== $m $t"; python evaluate.py --onnx deploy/${m}_int8_best.onnx --data /tmp/data/CRC-VAL-HE-7K --out results/${m}_int8_best --workers 4 2>&1 | tail -1 | cut -c1-140
done; echo FINALDONE
