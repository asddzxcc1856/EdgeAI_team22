# Local evaluation sets (which dataset rows were used)

Local stand-in evaluations only (not the official leaderboard set). `row` = index into the dataset split; reproduce with the shown
`--source/--lengths/--per-task/--seed/--tasks` flags of `python -m framework.benchmark.real_runner` (LongBench runs may also have used the env var `MAX_TOK` to drop over-long rows).

## `ex1-` — ruler, lengths [4096], per-task 2, seed 3, tasks all, cap 64 new tokens
25 samples; evaluated methods (6): identity, snapkv_r20_kivi2_ex, snapkv_r25_kivi2_ex, snapkv_r30_kivi2_ex, snapkv_r40_kivi2, snapkv_r40_kivi2_ex

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| cwe | 4096 | 3689 | `ruler-4096-cwe-3689` | 5202 |
| cwe | 4096 | 3965 | `ruler-4096-cwe-3965` | 5249 |
| fwe | 4096 | 1123 | `ruler-4096-fwe-1123` | 3870 |
| fwe | 4096 | 1209 | `ruler-4096-fwe-1209` | 3946 |
| niah_multikey_1 | 4096 | 2667 | `ruler-4096-niah_multikey_1-2667` | 3841 |
| niah_multikey_1 | 4096 | 2701 | `ruler-4096-niah_multikey_1-2701` | 3837 |
| niah_multikey_2 | 4096 | 637 | `ruler-4096-niah_multikey_2-637` | 4432 |
| niah_multikey_2 | 4096 | 766 | `ruler-4096-niah_multikey_2-766` | 4426 |
| niah_multikey_3 | 4096 | 5502 | `ruler-4096-niah_multikey_3-5502` | 3996 |
| niah_multikey_3 | 4096 | 5835 | `ruler-4096-niah_multikey_3-5835` | 3971 |
| niah_multiquery | 4096 | 6215 | `ruler-4096-niah_multiquery-6215` | 3858 |
| niah_multiquery | 4096 | 6434 | `ruler-4096-niah_multiquery-6434` | 3856 |
| niah_multivalue | 4096 | 5158 | `ruler-4096-niah_multivalue-5158` | 3840 |
| niah_multivalue | 4096 | 5273 | `ruler-4096-niah_multivalue-5273` | 3840 |
| niah_single_1 | 4096 | 101 | `ruler-4096-niah_single_1-101` | 3678 |
| niah_single_1 | 4096 | 236 | `ruler-4096-niah_single_1-236` | 3680 |
| niah_single_2 | 4096 | 3019 | `ruler-4096-niah_single_2-3019` | 3771 |
| niah_single_2 | 4096 | 3368 | `ruler-4096-niah_single_2-3368` | 3772 |
| niah_single_3 | 4096 | 2001 | `ruler-4096-niah_single_3-2001` | 3801 |
| niah_single_3 | 4096 | 2379 | `ruler-4096-niah_single_3-2379` | 3799 |
| qa_1 | 4096 | 1531 | `ruler-4096-qa_1-1531` | 3630 |
| qa_2 | 4096 | 4119 | `ruler-4096-qa_2-4119` | 3842 |
| qa_2 | 4096 | 4120 | `ruler-4096-qa_2-4120` | 4019 |
| vt | 4096 | 4573 | `ruler-4096-vt-4573` | 3830 |
| vt | 4096 | 4637 | `ruler-4096-vt-4637` | 3832 |

## `ex3-` — ruler, lengths [4096], per-task 2, seed 3, tasks all, cap 64 new tokens
22 samples; evaluated methods (6): xkv_g4_r192_288, xkv_g4_r256_384, xkv_g4_r256_384_q4, xkv_g4_r384_576, xkv_g4_r384_576_q4, xkv_g4_r384_576_q8

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| cwe | 4096 | 3689 | `ruler-4096-cwe-3689` | 5202 |
| cwe | 4096 | 3965 | `ruler-4096-cwe-3965` | 5249 |
| fwe | 4096 | 1123 | `ruler-4096-fwe-1123` | 3870 |
| fwe | 4096 | 1209 | `ruler-4096-fwe-1209` | 3946 |
| niah_multikey_1 | 4096 | 2667 | `ruler-4096-niah_multikey_1-2667` | 3841 |
| niah_multikey_1 | 4096 | 2701 | `ruler-4096-niah_multikey_1-2701` | 3837 |
| niah_multikey_2 | 4096 | 637 | `ruler-4096-niah_multikey_2-637` | 4432 |
| niah_multikey_2 | 4096 | 766 | `ruler-4096-niah_multikey_2-766` | 4426 |
| niah_multikey_3 | 4096 | 5502 | `ruler-4096-niah_multikey_3-5502` | 3996 |
| niah_multikey_3 | 4096 | 5835 | `ruler-4096-niah_multikey_3-5835` | 3971 |
| niah_multiquery | 4096 | 6215 | `ruler-4096-niah_multiquery-6215` | 3858 |
| niah_multiquery | 4096 | 6434 | `ruler-4096-niah_multiquery-6434` | 3856 |
| niah_multivalue | 4096 | 5158 | `ruler-4096-niah_multivalue-5158` | 3840 |
| niah_multivalue | 4096 | 5273 | `ruler-4096-niah_multivalue-5273` | 3840 |
| niah_single_1 | 4096 | 101 | `ruler-4096-niah_single_1-101` | 3678 |
| niah_single_1 | 4096 | 236 | `ruler-4096-niah_single_1-236` | 3680 |
| niah_single_2 | 4096 | 3019 | `ruler-4096-niah_single_2-3019` | 3771 |
| niah_single_2 | 4096 | 3368 | `ruler-4096-niah_single_2-3368` | 3772 |
| niah_single_3 | 4096 | 2001 | `ruler-4096-niah_single_3-2001` | 3801 |
| niah_single_3 | 4096 | 2379 | `ruler-4096-niah_single_3-2379` | 3799 |
| qa_1 | 4096 | 1531 | `ruler-4096-qa_1-1531` | 3630 |
| qa_2 | 4096 | 4119 | `ruler-4096-qa_2-4119` | 3842 |

## `ez1-` — ruler, lengths [4096], per-task 1, seed 3, tasks all, cap 64 new tokens
13 samples; evaluated methods (5): kivi_b2, kivi_b2_z, kivi_b3_z, kivi_b4, kivi_b4_z

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| cwe | 4096 | 3689 | `ruler-4096-cwe-3689` | 5202 |
| fwe | 4096 | 1123 | `ruler-4096-fwe-1123` | 3870 |
| niah_multikey_1 | 4096 | 2701 | `ruler-4096-niah_multikey_1-2701` | 3837 |
| niah_multikey_2 | 4096 | 637 | `ruler-4096-niah_multikey_2-637` | 4432 |
| niah_multikey_3 | 4096 | 5502 | `ruler-4096-niah_multikey_3-5502` | 3996 |
| niah_multiquery | 4096 | 6215 | `ruler-4096-niah_multiquery-6215` | 3858 |
| niah_multivalue | 4096 | 5158 | `ruler-4096-niah_multivalue-5158` | 3840 |
| niah_single_1 | 4096 | 101 | `ruler-4096-niah_single_1-101` | 3678 |
| niah_single_2 | 4096 | 3368 | `ruler-4096-niah_single_2-3368` | 3772 |
| niah_single_3 | 4096 | 2379 | `ruler-4096-niah_single_3-2379` | 3799 |
| qa_1 | 4096 | 1531 | `ruler-4096-qa_1-1531` | 3630 |
| qa_2 | 4096 | 4119 | `ruler-4096-qa_2-4119` | 3842 |
| vt | 4096 | 4637 | `ruler-4096-vt-4637` | 3832 |

## `hard8k-` — ruler, lengths [8192], per-task 3, seed 77, tasks ['vt', 'cwe', 'fwe', 'qa_1', 'qa_2', 'niah_multikey_3', 'niah_multivalue', 'niah_multiquery'], cap 128 new tokens
24 samples; evaluated methods (6): identity, kivi_b2_z, kvtc_a1.0, kvtc_a1.5, snapkv_r40_kivi2, snapkv_r60_kivi2

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| cwe | 8192 | 3787 | `ruler-8192-cwe-3787` | 11172 |
| cwe | 8192 | 3985 | `ruler-8192-cwe-3985` | 11138 |
| cwe | 8192 | 3994 | `ruler-8192-cwe-3994` | 11115 |
| fwe | 8192 | 1020 | `ruler-8192-fwe-1020` | 7967 |
| fwe | 8192 | 1188 | `ruler-8192-fwe-1188` | 7793 |
| fwe | 8192 | 1220 | `ruler-8192-fwe-1220` | 8287 |
| niah_multikey_3 | 8192 | 5624 | `ruler-8192-niah_multikey_3-5624` | 9689 |
| niah_multikey_3 | 8192 | 5917 | `ruler-8192-niah_multikey_3-5917` | 9575 |
| niah_multikey_3 | 8192 | 5945 | `ruler-8192-niah_multikey_3-5945` | 9680 |
| niah_multiquery | 8192 | 6031 | `ruler-8192-niah_multiquery-6031` | 7543 |
| niah_multiquery | 8192 | 6126 | `ruler-8192-niah_multiquery-6126` | 7553 |
| niah_multiquery | 8192 | 6444 | `ruler-8192-niah_multiquery-6444` | 7545 |
| niah_multivalue | 8192 | 5026 | `ruler-8192-niah_multivalue-5026` | 7530 |
| niah_multivalue | 8192 | 5082 | `ruler-8192-niah_multivalue-5082` | 7540 |
| niah_multivalue | 8192 | 5146 | `ruler-8192-niah_multivalue-5146` | 7535 |
| qa_1 | 8192 | 1501 | `ruler-8192-qa_1-1501` | 7742 |
| qa_1 | 8192 | 1916 | `ruler-8192-qa_1-1916` | 6213 |
| qa_1 | 8192 | 1995 | `ruler-8192-qa_1-1995` | 6899 |
| qa_2 | 8192 | 4127 | `ruler-8192-qa_2-4127` | 6754 |
| qa_2 | 8192 | 4389 | `ruler-8192-qa_2-4389` | 7978 |
| qa_2 | 8192 | 4395 | `ruler-8192-qa_2-4395` | 8420 |
| vt | 8192 | 4681 | `ruler-8192-vt-4681` | 7914 |
| vt | 8192 | 4699 | `ruler-8192-vt-4699` | 7912 |
| vt | 8192 | 4961 | `ruler-8192-vt-4961` | 7914 |

## `kt1-` — ruler, lengths [4096], per-task 1, seed 3, tasks all, cap 64 new tokens
13 samples; evaluated methods (5): kvtc_a0.75, kvtc_a1.0, kvtc_a1.5, kvtc_a2.0, kvtc_a3.0

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| cwe | 4096 | 3689 | `ruler-4096-cwe-3689` | 5202 |
| fwe | 4096 | 1123 | `ruler-4096-fwe-1123` | 3870 |
| niah_multikey_1 | 4096 | 2701 | `ruler-4096-niah_multikey_1-2701` | 3837 |
| niah_multikey_2 | 4096 | 637 | `ruler-4096-niah_multikey_2-637` | 4432 |
| niah_multikey_3 | 4096 | 5502 | `ruler-4096-niah_multikey_3-5502` | 3996 |
| niah_multiquery | 4096 | 6215 | `ruler-4096-niah_multiquery-6215` | 3858 |
| niah_multivalue | 4096 | 5158 | `ruler-4096-niah_multivalue-5158` | 3840 |
| niah_single_1 | 4096 | 101 | `ruler-4096-niah_single_1-101` | 3678 |
| niah_single_2 | 4096 | 3368 | `ruler-4096-niah_single_2-3368` | 3772 |
| niah_single_3 | 4096 | 2379 | `ruler-4096-niah_single_3-2379` | 3799 |
| qa_1 | 4096 | 1531 | `ruler-4096-qa_1-1531` | 3630 |
| qa_2 | 4096 | 4119 | `ruler-4096-qa_2-4119` | 3842 |
| vt | 4096 | 4637 | `ruler-4096-vt-4637` | 3832 |

## `kt2-` — ruler, lengths [4096, 8192], per-task 2, seed 11, tasks all, cap 64 new tokens
45 samples; evaluated methods (6): identity, kivi_b2_z, kvtc_a0.75, kvtc_a1.0, kvtc_a1.5, kvtc_a2.0

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| cwe | 4096 | 3542 | `ruler-4096-cwe-3542` | 5246 |
| cwe | 4096 | 3605 | `ruler-4096-cwe-3605` | 5386 |
| fwe | 4096 | 1110 | `ruler-4096-fwe-1110` | 3901 |
| fwe | 4096 | 1373 | `ruler-4096-fwe-1373` | 3878 |
| niah_multikey_1 | 4096 | 2533 | `ruler-4096-niah_multikey_1-2533` | 3837 |
| niah_multikey_1 | 4096 | 2799 | `ruler-4096-niah_multikey_1-2799` | 3840 |
| niah_multikey_2 | 4096 | 521 | `ruler-4096-niah_multikey_2-521` | 4398 |
| niah_multikey_2 | 4096 | 972 | `ruler-4096-niah_multikey_2-972` | 4429 |
| niah_multikey_3 | 4096 | 5503 | `ruler-4096-niah_multikey_3-5503` | 3990 |
| niah_multikey_3 | 4096 | 5600 | `ruler-4096-niah_multikey_3-5600` | 3963 |
| niah_multiquery | 4096 | 6032 | `ruler-4096-niah_multiquery-6032` | 3854 |
| niah_multiquery | 4096 | 6362 | `ruler-4096-niah_multiquery-6362` | 3858 |
| niah_multivalue | 4096 | 5243 | `ruler-4096-niah_multivalue-5243` | 3841 |
| niah_multivalue | 4096 | 5438 | `ruler-4096-niah_multivalue-5438` | 3845 |
| niah_single_1 | 4096 | 11 | `ruler-4096-niah_single_1-11` | 3676 |
| niah_single_1 | 4096 | 425 | `ruler-4096-niah_single_1-425` | 3678 |
| niah_single_2 | 4096 | 3090 | `ruler-4096-niah_single_2-3090` | 3773 |
| niah_single_2 | 4096 | 3374 | `ruler-4096-niah_single_2-3374` | 3775 |
| niah_single_3 | 4096 | 2275 | `ruler-4096-niah_single_3-2275` | 3797 |
| niah_single_3 | 4096 | 2358 | `ruler-4096-niah_single_3-2358` | 3795 |
| qa_1 | 4096 | 1531 | `ruler-4096-qa_1-1531` | 3630 |
| qa_2 | 4096 | 4436 | `ruler-4096-qa_2-4436` | 4062 |
| qa_2 | 4096 | 4468 | `ruler-4096-qa_2-4468` | 4108 |
| vt | 4096 | 4514 | `ruler-4096-vt-4514` | 3832 |
| vt | 4096 | 4532 | `ruler-4096-vt-4532` | 3836 |
| fwe | 8192 | 1402 | `ruler-8192-fwe-1402` | 7891 |
| fwe | 8192 | 1469 | `ruler-8192-fwe-1469` | 7880 |
| niah_multikey_1 | 8192 | 2631 | `ruler-8192-niah_multikey_1-2631` | 7535 |
| niah_multikey_1 | 8192 | 2977 | `ruler-8192-niah_multikey_1-2977` | 7539 |
| niah_multiquery | 8192 | 6306 | `ruler-8192-niah_multiquery-6306` | 7549 |
| niah_multiquery | 8192 | 6342 | `ruler-8192-niah_multiquery-6342` | 7555 |
| niah_multivalue | 8192 | 5117 | `ruler-8192-niah_multivalue-5117` | 7540 |
| niah_multivalue | 8192 | 5351 | `ruler-8192-niah_multivalue-5351` | 7530 |
| niah_single_1 | 8192 | 23 | `ruler-8192-niah_single_1-23` | 7876 |
| niah_single_1 | 8192 | 99 | `ruler-8192-niah_single_1-99` | 7878 |
| niah_single_2 | 8192 | 3007 | `ruler-8192-niah_single_2-3007` | 8058 |
| niah_single_2 | 8192 | 3198 | `ruler-8192-niah_single_2-3198` | 8056 |
| niah_single_3 | 8192 | 2329 | `ruler-8192-niah_single_3-2329` | 8085 |
| niah_single_3 | 8192 | 2387 | `ruler-8192-niah_single_3-2387` | 8084 |
| qa_1 | 8192 | 1685 | `ruler-8192-qa_1-1685` | 6174 |
| qa_1 | 8192 | 1690 | `ruler-8192-qa_1-1690` | 6178 |
| qa_2 | 8192 | 4249 | `ruler-8192-qa_2-4249` | 8529 |
| qa_2 | 8192 | 4366 | `ruler-8192-qa_2-4366` | 7994 |
| vt | 8192 | 4598 | `ruler-8192-vt-4598` | 7910 |
| vt | 8192 | 4645 | `ruler-8192-vt-4645` | 7914 |

## `lb1-` — longbench, lengths [4096, 8192, 16384], per-task 2, seed 5, tasks all, cap 32 new tokens
12 samples; evaluated methods (5): identity, kivi_b2, snapkv_r40_kivi2, snapkv_r40_kivi2_ex, snapkv_r60_kivi2

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| 2wikimqa | - | 133 | `longbench-2wikimqa-133` | 4912 |
| 2wikimqa | - | 26 | `longbench-2wikimqa-26` | 4825 |
| hotpotqa | - | 154 | `longbench-hotpotqa-154` | 6341 |
| hotpotqa | - | 197 | `longbench-hotpotqa-197` | 4668 |
| multifieldqa_en | - | 127 | `longbench-multifieldqa_en-127` | 7025 |
| multifieldqa_en | - | 81 | `longbench-multifieldqa_en-81` | 7194 |
| musique | - | 135 | `longbench-musique-135` | 7807 |
| musique | - | 191 | `longbench-musique-191` | 8206 |
| passage_count | - | 127 | `longbench-passage_count-127` | 8413 |
| passage_count | - | 51 | `longbench-passage_count-51` | 7026 |
| triviaqa | - | 123 | `longbench-triviaqa-123` | 7044 |
| triviaqa | - | 87 | `longbench-triviaqa-87` | 7368 |

## `lb12k-` — longbench, lengths [4096, 8192, 16384], per-task 3, seed 91, tasks all, cap 64 new tokens
20 samples; evaluated methods (7): identity, kivi_b2_z, kvtc_a1.5, kvzap_r60_kivi2, snapkv_r40_kivi2, snapkv_r60_kivi2, tova_r60_kivi2

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| 2wikimqa | - | 190 | `longbench-2wikimqa-190` | 9728 |
| 2wikimqa | - | 56 | `longbench-2wikimqa-56` | 6269 |
| 2wikimqa | - | 59 | `longbench-2wikimqa-59` | 4580 |
| hotpotqa | - | 154 | `longbench-hotpotqa-154` | 6341 |
| hotpotqa | - | 199 | `longbench-hotpotqa-199` | 6603 |
| hotpotqa | - | 54 | `longbench-hotpotqa-54` | 9386 |
| multifieldqa_en | - | 40 | `longbench-multifieldqa_en-40` | 4379 |
| multifieldqa_en | - | 69 | `longbench-multifieldqa_en-69` | 5595 |
| multifieldqa_en | - | 88 | `longbench-multifieldqa_en-88` | 6527 |
| musique | - | 191 | `longbench-musique-191` | 8206 |
| musique | - | 37 | `longbench-musique-37` | 11724 |
| musique | - | 68 | `longbench-musique-68` | 6812 |
| passage_count | - | 132 | `longbench-passage_count-132` | 9140 |
| passage_count | - | 55 | `longbench-passage_count-55` | 11204 |
| passage_retrieval_en | - | 160 | `longbench-passage_retrieval_en-160` | 10897 |
| passage_retrieval_en | - | 79 | `longbench-passage_retrieval_en-79` | 11850 |
| passage_retrieval_en | - | 86 | `longbench-passage_retrieval_en-86` | 11661 |
| triviaqa | - | 118 | `longbench-triviaqa-118` | 4574 |
| triviaqa | - | 21 | `longbench-triviaqa-21` | 5138 |
| triviaqa | - | 51 | `longbench-triviaqa-51` | 11862 |

## `os1-` — ruler, lengths [4096], per-task 2, seed 3, tasks all, cap 64 new tokens
12 samples; evaluated methods (8): kivi_b2, kivi_b2_z, kivi_b4, official_oscar_k2v2, official_oscar_k2v2_r64, official_oscar_k2v2_z, official_oscar_k3v2, official_oscar_k4v2

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| cwe | 4096 | 3689 | `ruler-4096-cwe-3689` | 5202 |
| cwe | 4096 | 3965 | `ruler-4096-cwe-3965` | 5249 |
| fwe | 4096 | 1123 | `ruler-4096-fwe-1123` | 3870 |
| fwe | 4096 | 1209 | `ruler-4096-fwe-1209` | 3946 |
| niah_multikey_1 | 4096 | 2667 | `ruler-4096-niah_multikey_1-2667` | 3841 |
| niah_multikey_1 | 4096 | 2701 | `ruler-4096-niah_multikey_1-2701` | 3837 |
| niah_multikey_2 | 4096 | 637 | `ruler-4096-niah_multikey_2-637` | 4432 |
| niah_multikey_2 | 4096 | 766 | `ruler-4096-niah_multikey_2-766` | 4426 |
| niah_multikey_3 | 4096 | 5502 | `ruler-4096-niah_multikey_3-5502` | 3996 |
| niah_multikey_3 | 4096 | 5835 | `ruler-4096-niah_multikey_3-5835` | 3971 |
| niah_multiquery | 4096 | 6215 | `ruler-4096-niah_multiquery-6215` | 3858 |
| niah_multiquery | 4096 | 6434 | `ruler-4096-niah_multiquery-6434` | 3856 |

## `ruler4k-` — ruler, lengths [4096], per-task 1, seed 0, tasks all, cap 64 new tokens
13 samples; evaluated methods (18): gear_b2_r16, gear_b2_r4, identity, kivi_b2, kivi_b2_g128, kivi_b4, kivi_b4_g128, kivi_b8, snapkv_pyr_r25, snapkv_r25, snapkv_r25_kivi4, snapkv_r50, snapkv_r50_kivi2, snapkv_r50_kivi4, streaming_r25, streaming_r50, tokquant_b2, tokquant_b4

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| cwe | 4096 | 3676 | `ruler-4096-cwe-3676` | 5116 |
| fwe | 4096 | 1349 | `ruler-4096-fwe-1349` | 3956 |
| niah_multikey_1 | 4096 | 2844 | `ruler-4096-niah_multikey_1-2844` | 3840 |
| niah_multikey_2 | 4096 | 619 | `ruler-4096-niah_multikey_2-619` | 4422 |
| niah_multikey_3 | 4096 | 5648 | `ruler-4096-niah_multikey_3-5648` | 3966 |
| niah_multiquery | 4096 | 6174 | `ruler-4096-niah_multiquery-6174` | 3856 |
| niah_multivalue | 4096 | 5085 | `ruler-4096-niah_multivalue-5085` | 3830 |
| niah_single_1 | 4096 | 491 | `ruler-4096-niah_single_1-491` | 3678 |
| niah_single_2 | 4096 | 3348 | `ruler-4096-niah_single_2-3348` | 3771 |
| niah_single_3 | 4096 | 2110 | `ruler-4096-niah_single_3-2110` | 3798 |
| qa_1 | 4096 | 1531 | `ruler-4096-qa_1-1531` | 3630 |
| qa_2 | 4096 | 4467 | `ruler-4096-qa_2-4467` | 4203 |
| vt | 4096 | 4710 | `ruler-4096-vt-4710` | 3830 |

## `u16k-` — ruler, lengths [16384], per-task 1, seed 31, tasks all, cap 32 new tokens
10 samples; evaluated methods (4): identity, kivi_b2_z, kvtc_a1.0, kvtc_a1.5

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| fwe | 16384 | 1393 | `ruler-16384-fwe-1393` | 15028 |
| niah_multikey_1 | 16384 | 2586 | `ruler-16384-niah_multikey_1-2586` | 16003 |
| niah_multiquery | 16384 | 6435 | `ruler-16384-niah_multiquery-6435` | 16024 |
| niah_multivalue | 16384 | 5388 | `ruler-16384-niah_multivalue-5388` | 16011 |
| niah_single_1 | 16384 | 5 | `ruler-16384-niah_single_1-5` | 15678 |
| niah_single_2 | 16384 | 3267 | `ruler-16384-niah_single_2-3267` | 15941 |
| niah_single_3 | 16384 | 2423 | `ruler-16384-niah_single_3-2423` | 15963 |
| qa_1 | 16384 | 1871 | `ruler-16384-qa_1-1871` | 12056 |
| qa_2 | 16384 | 4177 | `ruler-16384-qa_2-4177` | 15452 |
| vt | 16384 | 4925 | `ruler-16384-vt-4925` | 16309 |

## `u4k-` — ruler, lengths [4096], per-task 2, seed 21, tasks all, cap 64 new tokens
25 samples; evaluated methods (40): adakv_r40_kivi2, adakv_r60_kivi2, chunkkv_r60_kivi2, chunkkv_r60_kivi2_ex, duolike_kivi2, duolike_kivi4, entrokv_r60_kivi2, fastkvzip_r40_kivi2, fastkvzip_r60_kivi2, h2o_r60_kivi2, identity, kivi_b2_z, kivi_b4, kvtc_a1.0, kvtc_a1.25, kvtc_a1.5, kvtc_a1.75, kvzap_r60_kivi2, kvzapmlp_r60_kivi2, mixkvq_25_4_2_v2, mixkvq_25_4_2_v4, official_oscar_k2v2_z, polar_k3_3v3, prkv_r60_kivi2, puzzlekv_r16_14, puzzlekv_r16_14_q4_z, puzzlekv_r8_6_q4_z, rocketkv_s1_r60_kivi2, snapkv_r60_kivi2, starkv_e97_q8_z, starkv_e99_q8_z, think_p30_kivi4_z, think_p40_kivi2, think_p40_kivi4, think_p50_kivi4, tova_r60_kivi2, turbo_k2v2, turbo_k3v3, turbo_k4v4, xkv_g4_r384_576_q8_z

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| cwe | 4096 | 3721 | `ruler-4096-cwe-3721` | 5264 |
| cwe | 4096 | 3955 | `ruler-4096-cwe-3955` | 5239 |
| fwe | 4096 | 1166 | `ruler-4096-fwe-1166` | 4051 |
| fwe | 4096 | 1215 | `ruler-4096-fwe-1215` | 4211 |
| niah_multikey_1 | 4096 | 2510 | `ruler-4096-niah_multikey_1-2510` | 3839 |
| niah_multikey_1 | 4096 | 2969 | `ruler-4096-niah_multikey_1-2969` | 3840 |
| niah_multikey_2 | 4096 | 587 | `ruler-4096-niah_multikey_2-587` | 4434 |
| niah_multikey_2 | 4096 | 859 | `ruler-4096-niah_multikey_2-859` | 4436 |
| niah_multikey_3 | 4096 | 5852 | `ruler-4096-niah_multikey_3-5852` | 3944 |
| niah_multikey_3 | 4096 | 5983 | `ruler-4096-niah_multikey_3-5983` | 3985 |
| niah_multiquery | 4096 | 6051 | `ruler-4096-niah_multiquery-6051` | 3866 |
| niah_multiquery | 4096 | 6102 | `ruler-4096-niah_multiquery-6102` | 3858 |
| niah_multivalue | 4096 | 5432 | `ruler-4096-niah_multivalue-5432` | 3845 |
| niah_multivalue | 4096 | 5492 | `ruler-4096-niah_multivalue-5492` | 3840 |
| niah_single_1 | 4096 | 109 | `ruler-4096-niah_single_1-109` | 3680 |
| niah_single_1 | 4096 | 375 | `ruler-4096-niah_single_1-375` | 3678 |
| niah_single_2 | 4096 | 3244 | `ruler-4096-niah_single_2-3244` | 3773 |
| niah_single_2 | 4096 | 3458 | `ruler-4096-niah_single_2-3458` | 3771 |
| niah_single_3 | 4096 | 2242 | `ruler-4096-niah_single_3-2242` | 3794 |
| niah_single_3 | 4096 | 2268 | `ruler-4096-niah_single_3-2268` | 3797 |
| qa_1 | 4096 | 1531 | `ruler-4096-qa_1-1531` | 3630 |
| qa_2 | 4096 | 4359 | `ruler-4096-qa_2-4359` | 4101 |
| qa_2 | 4096 | 4426 | `ruler-4096-qa_2-4426` | 3896 |
| vt | 4096 | 4608 | `ruler-4096-vt-4608` | 3834 |
| vt | 4096 | 4844 | `ruler-4096-vt-4844` | 3828 |

## `ulb-` — longbench, lengths [4096, 8192, 16384], per-task 3, seed 41, tasks all, cap 48 new tokens
18 samples; evaluated methods (5): identity, kivi_b2_z, kvtc_a1.0, kvtc_a1.5, snapkv_r60_kivi2

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| 2wikimqa | - | 125 | `longbench-2wikimqa-125` | 7902 |
| 2wikimqa | - | 5 | `longbench-2wikimqa-5` | 7859 |
| 2wikimqa | - | 59 | `longbench-2wikimqa-59` | 4580 |
| hotpotqa | - | 114 | `longbench-hotpotqa-114` | 4748 |
| hotpotqa | - | 154 | `longbench-hotpotqa-154` | 6341 |
| hotpotqa | - | 187 | `longbench-hotpotqa-187` | 8055 |
| multifieldqa_en | - | 148 | `longbench-multifieldqa_en-148` | 7969 |
| multifieldqa_en | - | 68 | `longbench-multifieldqa_en-68` | 3904 |
| multifieldqa_en | - | 69 | `longbench-multifieldqa_en-69` | 5595 |
| musique | - | 135 | `longbench-musique-135` | 7807 |
| musique | - | 191 | `longbench-musique-191` | 8206 |
| musique | - | 68 | `longbench-musique-68` | 6812 |
| passage_count | - | 103 | `longbench-passage_count-103` | 8651 |
| passage_count | - | 152 | `longbench-passage_count-152` | 6892 |
| passage_count | - | 19 | `longbench-passage_count-19` | 7918 |
| triviaqa | - | 152 | `longbench-triviaqa-152` | 7369 |
| triviaqa | - | 165 | `longbench-triviaqa-165` | 4529 |
| triviaqa | - | 42 | `longbench-triviaqa-42` | 3646 |

## `val1-` — ruler, lengths [4096, 8192, 16384], per-task 3, seed 1, tasks all, cap 64 new tokens
106 samples; evaluated methods (14): gear_b2_r4, identity, kivi_b2, kivi_b2_g128, kivi_b4, official_pyramidkv_r50_kivi2, official_snapkv_r40_kivi2, official_snapkv_r50_kivi2, official_snapkv_r50_kivi4, official_snapkv_r60_kivi2, snapkv_r40_kivi2, snapkv_r50_kivi2, snapkv_r50_kivi4, snapkv_r60_kivi2

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| fwe | 16384 | 1002 | `ruler-16384-fwe-1002` | 15522 |
| fwe | 16384 | 1125 | `ruler-16384-fwe-1125` | 15563 |
| fwe | 16384 | 1266 | `ruler-16384-fwe-1266` | 14122 |
| niah_multikey_1 | 16384 | 2543 | `ruler-16384-niah_multikey_1-2543` | 16006 |
| niah_multikey_1 | 16384 | 2733 | `ruler-16384-niah_multikey_1-2733` | 16005 |
| niah_multikey_1 | 16384 | 2932 | `ruler-16384-niah_multikey_1-2932` | 16001 |
| niah_multiquery | 16384 | 6003 | `ruler-16384-niah_multiquery-6003` | 16014 |
| niah_multiquery | 16384 | 6066 | `ruler-16384-niah_multiquery-6066` | 16022 |
| niah_multiquery | 16384 | 6295 | `ruler-16384-niah_multiquery-6295` | 16020 |
| niah_multivalue | 16384 | 5242 | `ruler-16384-niah_multivalue-5242` | 16001 |
| niah_multivalue | 16384 | 5373 | `ruler-16384-niah_multivalue-5373` | 16001 |
| niah_multivalue | 16384 | 5472 | `ruler-16384-niah_multivalue-5472` | 16006 |
| niah_single_1 | 16384 | 151 | `ruler-16384-niah_single_1-151` | 15676 |
| niah_single_1 | 16384 | 232 | `ruler-16384-niah_single_1-232` | 15674 |
| niah_single_1 | 16384 | 387 | `ruler-16384-niah_single_1-387` | 15678 |
| niah_single_2 | 16384 | 3243 | `ruler-16384-niah_single_2-3243` | 15939 |
| niah_single_2 | 16384 | 3316 | `ruler-16384-niah_single_2-3316` | 15935 |
| niah_single_2 | 16384 | 3340 | `ruler-16384-niah_single_2-3340` | 15935 |
| niah_single_3 | 16384 | 2276 | `ruler-16384-niah_single_3-2276` | 15964 |
| niah_single_3 | 16384 | 2313 | `ruler-16384-niah_single_3-2313` | 15964 |
| niah_single_3 | 16384 | 2316 | `ruler-16384-niah_single_3-2316` | 15966 |
| qa_1 | 16384 | 1532 | `ruler-16384-qa_1-1532` | 14489 |
| qa_1 | 16384 | 1692 | `ruler-16384-qa_1-1692` | 12493 |
| qa_1 | 16384 | 1855 | `ruler-16384-qa_1-1855` | 13083 |
| qa_2 | 16384 | 4060 | `ruler-16384-qa_2-4060` | 15459 |
| qa_2 | 16384 | 4135 | `ruler-16384-qa_2-4135` | 15800 |
| qa_2 | 16384 | 4316 | `ruler-16384-qa_2-4316` | 15646 |
| vt | 16384 | 4566 | `ruler-16384-vt-4566` | 16312 |
| vt | 16384 | 4576 | `ruler-16384-vt-4576` | 16310 |
| vt | 16384 | 4729 | `ruler-16384-vt-4729` | 16314 |
| cwe | 4096 | 3655 | `ruler-4096-cwe-3655` | 5135 |
| cwe | 4096 | 3802 | `ruler-4096-cwe-3802` | 5212 |
| cwe | 4096 | 3803 | `ruler-4096-cwe-3803` | 5283 |
| fwe | 4096 | 1045 | `ruler-4096-fwe-1045` | 3854 |
| fwe | 4096 | 1046 | `ruler-4096-fwe-1046` | 3926 |
| fwe | 4096 | 1278 | `ruler-4096-fwe-1278` | 3953 |
| niah_multikey_1 | 4096 | 2512 | `ruler-4096-niah_multikey_1-2512` | 3840 |
| niah_multikey_1 | 4096 | 2706 | `ruler-4096-niah_multikey_1-2706` | 3840 |
| niah_multikey_1 | 4096 | 2772 | `ruler-4096-niah_multikey_1-2772` | 3840 |
| niah_multikey_2 | 4096 | 569 | `ruler-4096-niah_multikey_2-569` | 4451 |
| niah_multikey_2 | 4096 | 688 | `ruler-4096-niah_multikey_2-688` | 4433 |
| niah_multikey_2 | 4096 | 784 | `ruler-4096-niah_multikey_2-784` | 4439 |
| niah_multikey_3 | 4096 | 5510 | `ruler-4096-niah_multikey_3-5510` | 3988 |
| niah_multikey_3 | 4096 | 5604 | `ruler-4096-niah_multikey_3-5604` | 3946 |
| niah_multikey_3 | 4096 | 5774 | `ruler-4096-niah_multikey_3-5774` | 3955 |
| niah_multiquery | 4096 | 6282 | `ruler-4096-niah_multiquery-6282` | 3856 |
| niah_multiquery | 4096 | 6340 | `ruler-4096-niah_multiquery-6340` | 3852 |
| niah_multiquery | 4096 | 6359 | `ruler-4096-niah_multiquery-6359` | 3858 |
| niah_multivalue | 4096 | 5055 | `ruler-4096-niah_multivalue-5055` | 3840 |
| niah_multivalue | 4096 | 5313 | `ruler-4096-niah_multivalue-5313` | 3850 |
| niah_multivalue | 4096 | 5408 | `ruler-4096-niah_multivalue-5408` | 3845 |
| niah_single_1 | 4096 | 229 | `ruler-4096-niah_single_1-229` | 3676 |
| niah_single_1 | 4096 | 262 | `ruler-4096-niah_single_1-262` | 3678 |
| niah_single_1 | 4096 | 430 | `ruler-4096-niah_single_1-430` | 3676 |
| niah_single_2 | 4096 | 3206 | `ruler-4096-niah_single_2-3206` | 3779 |
| niah_single_2 | 4096 | 3289 | `ruler-4096-niah_single_2-3289` | 3771 |
| niah_single_2 | 4096 | 3452 | `ruler-4096-niah_single_2-3452` | 3773 |
| niah_single_3 | 4096 | 2073 | `ruler-4096-niah_single_3-2073` | 3797 |
| niah_single_3 | 4096 | 2242 | `ruler-4096-niah_single_3-2242` | 3794 |
| niah_single_3 | 4096 | 2251 | `ruler-4096-niah_single_3-2251` | 3796 |
| qa_1 | 4096 | 1531 | `ruler-4096-qa_1-1531` | 3630 |
| qa_2 | 4096 | 4011 | `ruler-4096-qa_2-4011` | 4104 |
| qa_2 | 4096 | 4019 | `ruler-4096-qa_2-4019` | 3873 |
| qa_2 | 4096 | 4037 | `ruler-4096-qa_2-4037` | 3835 |
| vt | 4096 | 4725 | `ruler-4096-vt-4725` | 3830 |
| vt | 4096 | 4879 | `ruler-4096-vt-4879` | 3832 |
| vt | 4096 | 4934 | `ruler-4096-vt-4934` | 3834 |
| cwe | 8192 | 3552 | `ruler-8192-cwe-3552` | 11122 |
| cwe | 8192 | 3650 | `ruler-8192-cwe-3650` | 10993 |
| cwe | 8192 | 3702 | `ruler-8192-cwe-3702` | 11147 |
| fwe | 8192 | 1247 | `ruler-8192-fwe-1247` | 7339 |
| fwe | 8192 | 1332 | `ruler-8192-fwe-1332` | 8149 |
| fwe | 8192 | 1394 | `ruler-8192-fwe-1394` | 8059 |
| niah_multikey_1 | 8192 | 2517 | `ruler-8192-niah_multikey_1-2517` | 7536 |
| niah_multikey_1 | 8192 | 2816 | `ruler-8192-niah_multikey_1-2816` | 7530 |
| niah_multikey_1 | 8192 | 2958 | `ruler-8192-niah_multikey_1-2958` | 7531 |
| niah_multikey_2 | 8192 | 713 | `ruler-8192-niah_multikey_2-713` | 9348 |
| niah_multikey_2 | 8192 | 900 | `ruler-8192-niah_multikey_2-900` | 9321 |
| niah_multikey_2 | 8192 | 955 | `ruler-8192-niah_multikey_2-955` | 9347 |
| niah_multikey_3 | 8192 | 5567 | `ruler-8192-niah_multikey_3-5567` | 9651 |
| niah_multikey_3 | 8192 | 5875 | `ruler-8192-niah_multikey_3-5875` | 9662 |
| niah_multikey_3 | 8192 | 5951 | `ruler-8192-niah_multikey_3-5951` | 9646 |
| niah_multiquery | 8192 | 6140 | `ruler-8192-niah_multiquery-6140` | 7557 |
| niah_multiquery | 8192 | 6193 | `ruler-8192-niah_multiquery-6193` | 7559 |
| niah_multiquery | 8192 | 6223 | `ruler-8192-niah_multiquery-6223` | 7545 |
| niah_multivalue | 8192 | 5023 | `ruler-8192-niah_multivalue-5023` | 7530 |
| niah_multivalue | 8192 | 5030 | `ruler-8192-niah_multivalue-5030` | 7535 |
| niah_multivalue | 8192 | 5395 | `ruler-8192-niah_multivalue-5395` | 7535 |
| niah_single_1 | 8192 | 153 | `ruler-8192-niah_single_1-153` | 7876 |
| niah_single_1 | 8192 | 239 | `ruler-8192-niah_single_1-239` | 7878 |
| niah_single_1 | 8192 | 457 | `ruler-8192-niah_single_1-457` | 7880 |
| niah_single_2 | 8192 | 3001 | `ruler-8192-niah_single_2-3001` | 8058 |
| niah_single_2 | 8192 | 3208 | `ruler-8192-niah_single_2-3208` | 8058 |
| niah_single_2 | 8192 | 3387 | `ruler-8192-niah_single_2-3387` | 8060 |
| niah_single_3 | 8192 | 2005 | `ruler-8192-niah_single_3-2005` | 8084 |
| niah_single_3 | 8192 | 2131 | `ruler-8192-niah_single_3-2131` | 8084 |
| niah_single_3 | 8192 | 2170 | `ruler-8192-niah_single_3-2170` | 8082 |
| qa_1 | 8192 | 1585 | `ruler-8192-qa_1-1585` | 7599 |
| qa_1 | 8192 | 1799 | `ruler-8192-qa_1-1799` | 6319 |
| qa_1 | 8192 | 1910 | `ruler-8192-qa_1-1910` | 6017 |
| qa_2 | 8192 | 4110 | `ruler-8192-qa_2-4110` | 7103 |
| qa_2 | 8192 | 4415 | `ruler-8192-qa_2-4415` | 7860 |
| qa_2 | 8192 | 4483 | `ruler-8192-qa_2-4483` | 7191 |
| vt | 8192 | 4582 | `ruler-8192-vt-4582` | 7912 |
| vt | 8192 | 4795 | `ruler-8192-vt-4795` | 7911 |
| vt | 8192 | 4958 | `ruler-8192-vt-4958` | 7910 |

## `val2-` — ruler, lengths [8192, 16384], per-task 1, seed 1, tasks all, cap 64 new tokens
13 samples; evaluated methods (5): identity, kivi_b2, snapkv_r40_kivi2, snapkv_r50_kivi2, snapkv_r60_kivi2

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
| cwe | 8192 | 3650 | `ruler-8192-cwe-3650` | 10993 |
| fwe | 8192 | 1247 | `ruler-8192-fwe-1247` | 7339 |
| niah_multikey_1 | 8192 | 2517 | `ruler-8192-niah_multikey_1-2517` | 7536 |
| niah_multikey_2 | 8192 | 713 | `ruler-8192-niah_multikey_2-713` | 9348 |
| niah_multikey_3 | 8192 | 5875 | `ruler-8192-niah_multikey_3-5875` | 9662 |
| niah_multiquery | 8192 | 6223 | `ruler-8192-niah_multiquery-6223` | 7545 |
| niah_multivalue | 8192 | 5023 | `ruler-8192-niah_multivalue-5023` | 7530 |
| niah_single_1 | 8192 | 153 | `ruler-8192-niah_single_1-153` | 7876 |
| niah_single_2 | 8192 | 3001 | `ruler-8192-niah_single_2-3001` | 8058 |
| niah_single_3 | 8192 | 2005 | `ruler-8192-niah_single_3-2005` | 8084 |
| qa_1 | 8192 | 1910 | `ruler-8192-qa_1-1910` | 6017 |
| qa_2 | 8192 | 4415 | `ruler-8192-qa_2-4415` | 7860 |
| vt | 8192 | 4958 | `ruler-8192-vt-4958` | 7910 |

## `val3-` — ruler, lengths [16384], per-task 1, seed 1, tasks all, cap 64 new tokens
0 samples; evaluated methods (4): identity, snapkv_r40_kivi2, snapkv_r50_kivi2, snapkv_r60_kivi2

| task | length cfg | row index | sample id | tokens |
|---|---|---|---|---|
