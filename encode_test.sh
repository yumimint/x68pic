#! /bin/bash
cmd=x68pic
input=-
opt="--reform L256 --force"
dither="--dither=1"

# X68 = 0
$cmd $input x68_4.pic $opt -t0 -b4
$cmd $input x68_8.pic $opt -t0 -b8
$cmd $input x68_15.pic $opt -t0 -b15 $dither
$cmd $input x68_16.pic $opt -t0 -b16 $dither

# PC88VA = 1
$cmd $input pc88va_8.pic $opt -t1 -b8 $dither
$cmd $input pc88va_8_mode2.pic $opt -t1 -b8 $dither -m2
$cmd $input pc88va_12.pic $opt -t1 -b12 $dither
$cmd $input pc88va_16.pic $opt -t1 -b16 $dither

# FMTOWNS = 2
$cmd $input towns_15.pic $opt -t2 -b15 $dither

# MAC = 3
$cmd $input mac_15.pic $opt -t3 -b15 $dither

# general purpose = 15
$cmd $input gp_4.pic $opt -t15 -b4
$cmd $input gp_8.pic $opt -t15 -b8
$cmd $input gp_12.pic $opt -t15 -b12 $dither
$cmd $input gp_15.pic $opt -t15 -b15 $dither
$cmd $input gp_16.pic $opt -t15 -b16 $dither
$cmd $input gp_24.pic $opt -t15 -b24
