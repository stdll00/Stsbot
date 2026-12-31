# network.pt

ウォッチャーのランを進める Transformer（1,325万、16ビット）。`a20train.deep` と `a20train.evaluate` で読み込む。Apotheosis v2.0.0 のエンジンが必要で、`stsbot` の既定の方策とブラウザ版は使わない。作り方と成績は[実験の記録](../../../experiments/watcher-network/README.md)にある。

出発点は [Apotheosis](https://github.com/StS-Apotheosis/Apotheosis) v2.0.0 の公開モデル `silent_sbc3`。次の条件で配布されている。

```
MIT License

Copyright (c) 2026 Kevin Kainan Li and contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
