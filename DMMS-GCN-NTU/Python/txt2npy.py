#!/usr/bin/env python
# coding=utf-8

"""
将 NTU RGB+D 数据集中的 skeleton 文本转换为 numpy 数组，便于高效加载。
新增：参数化输入/输出路径，Windows 兼容。
"""

import numpy as np
import os
import sys
import argparse
from pathlib import Path

toolbar_width = 50
def _print_toolbar(rate, annotation=''):
    sys.stdout.write(f"{annotation}[")
    for i in range(toolbar_width):
        if i * 1.0 / toolbar_width > rate:
            sys.stdout.write(' ')
        else:
            sys.stdout.write('-')
        sys.stdout.flush()
    sys.stdout.write(']\r')

def _end_toolbar():
    sys.stdout.write('\n')

def _load_missing_file(path):
    if not path or not os.path.exists(path):
        return {}
    missing_files = dict()
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and line not in missing_files:
                missing_files[line] = True
    return missing_files

def _read_skeleton(file_path, save_skelxyz=True, save_rgbxy=True, save_depthxy=True):
    with open(file_path, 'r') as f:
        datas = f.readlines()
    max_body = 4
    njoints = 25

    nframe = int(datas[0][:-1])
    bodymat = dict()
    # 文件名去除扩展名，如 S001C002P003R002A013.skeleton -> S001C002P003R002A013
    bn = Path(file_path).name
    if bn.endswith('.skeleton'):
        bodymat['file_name'] = bn[:-9]
    else:
        bodymat['file_name'] = bn
    nbody = int(datas[1][:-1])
    bodymat['nbodys'] = []
    bodymat['njoints'] = njoints
    for body in range(max_body):
        if save_skelxyz:
            bodymat[f'skel_body{body}'] = np.zeros((nframe, njoints, 3))
        if save_rgbxy:
            bodymat[f'rgb_body{body}'] = np.zeros((nframe, njoints, 2))
        if save_depthxy:
            bodymat[f'depth_body{body}'] = np.zeros((nframe, njoints, 2))
    # 读取帧
    cursor = 0
    for frame in range(nframe):
        cursor += 1
        bodycount = int(datas[cursor][:-1])
        if bodycount == 0:
            continue
        bodymat['nbodys'].append(bodycount)
        for body in range(bodycount):
            cursor += 1
            skel_body = f'skel_body{body}'
            rgb_body = f'rgb_body{body}'
            depth_body = f'depth_body{body}'

            bodyinfo = datas[cursor][:-1].split(' ')
            cursor += 1

            njoints = int(datas[cursor][:-1])
            for joint in range(njoints):
                cursor += 1
                jointinfo = datas[cursor][:-1].split(' ')
                jointinfo = np.array(list(map(float, jointinfo)))
                if save_skelxyz:
                    bodymat[skel_body][frame, joint] = jointinfo[:3]
                if save_depthxy:
                    bodymat[depth_body][frame, joint] = jointinfo[3:5]
                if save_rgbxy:
                    bodymat[rgb_body][frame, joint] = jointinfo[5:7]
    # 修剪多余 body
    if bodymat['nbodys']:
        max_bodys = max(bodymat['nbodys'])
    else:
        max_bodys = 0
    for each in range(max_body):
        if each >= max_bodys:
            if save_skelxyz:
                bodymat.pop(f'skel_body{each}', None)
            if save_rgbxy:
                bodymat.pop(f'rgb_body{each}', None)
            if save_depthxy:
                bodymat.pop(f'depth_body{each}', None)
    return bodymat


def main():
    parser = argparse.ArgumentParser(description='NTU skeleton 文本转 numpy')
    parser.add_argument('--input', type=str, required=True, help='NTU skeleton 文本目录 (nturgb+d_skeletons)')
    parser.add_argument('--output', type=str, required=True, help='输出 .skeleton.npy 目录')
    parser.add_argument('--missing-list', type=str, default='', help='可选：缺失样本列表文件')
    parser.add_argument('--setup-range', type=str, default='', help='可选：限制S编号范围，如"1-17"')
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    missing_files = _load_missing_file(args.missing_list)

    datalist = sorted([f for f in os.listdir(in_dir) if f.endswith('.skeleton')])
    already_exist = set(os.listdir(out_dir))

    # 解析 setup 范围
    step_ranges = None
    if args.setup_range:
        try:
            a, b = args.setup_range.split('-')
            step_ranges = list(range(int(a), int(b) + 1))
        except Exception:
            step_ranges = None

    for ind, each in enumerate(datalist):
        _print_toolbar(ind * 1.0 / max(len(datalist), 1),
                       '({:>5}/{:<5})'.format(ind + 1, len(datalist)))
        # 过滤 S 范围
        try:
            S = int(each[1:4])
        except Exception:
            S = None
        if step_ranges and (S is not None) and (S not in step_ranges):
            continue
        # 已存在
        npy_name = each + '.npy'
        if npy_name in already_exist:
            continue
        # 缺失列表
        if each[:20] in missing_files:
            continue
        loadname = str(in_dir / each)
        try:
            mat = _read_skeleton(loadname)
            mat = np.array(mat, dtype=object)
            save_path = str(out_dir / npy_name)
            np.save(save_path, mat)
        except Exception as e:
            print(f"解析失败 {each}: {e}")
            continue
    _end_toolbar()


if __name__ == '__main__':
    main()
    
