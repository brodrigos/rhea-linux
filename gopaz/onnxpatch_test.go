package main

import "testing"

func gsTestValueInfo(name string, et int) []byte {
	tt := writeFields([]pbField{{1, 0, appendVarint(nil, uint64(et))}})
	tp := writeFields([]pbField{{1, 2, tt}})
	return writeFields([]pbField{{1, 2, []byte(name)}, {2, 2, tp}})
}

func gsTestAttrStr(name, val string) []byte {
	return writeFields([]pbField{
		{1, 2, []byte(name)},
		{20, 0, appendVarint(nil, 3)}, // AttributeProto.STRING
		{4, 2, []byte(val)},
	})
}

func gsTestModel(xType, gridType int, mode, padding string) []byte {
	node := writeFields([]pbField{
		{1, 2, []byte("x")}, {1, 2, []byte("grid")},
		{2, 2, []byte("y")}, {4, 2, []byte("GridSample")},
		{5, 2, gsTestAttrStr("mode", mode)},
		{5, 2, gsTestAttrStr("padding_mode", padding)},
	})
	graph := writeFields([]pbField{
		{1, 2, node}, {2, 2, []byte("g")},
		{11, 2, gsTestValueInfo("x", xType)},
		{11, 2, gsTestValueInfo("grid", gridType)},
		{12, 2, gsTestValueInfo("y", xType)},
	})
	return writeFields([]pbField{{7, 2, graph}})
}

func TestPatchGridSampleFp32(t *testing.T) {
	patched, changed, err := PatchGridSampleFp32(gsTestModel(wdFloat16, wdFloat16, "bilinear", "border"))
	if err != nil || !changed {
		t.Fatalf("fp16 model: changed=%v err=%v", changed, err)
	}
	if _, again, err := PatchGridSampleFp32(patched); err != nil || again {
		t.Fatalf("second patch: changed=%v err=%v", again, err)
	}
	if _, changed, err := PatchGridSampleFp32(gsTestModel(wdFloat, wdFloat, "bilinear", "border")); err != nil || changed {
		t.Fatalf("fp32 model: changed=%v err=%v", changed, err)
	}
	if _, changed, err := PatchGridSampleFp32(gsTestModel(wdFloat16, wdFloat16, "bilinear", "reflection")); err != nil || changed {
		t.Fatalf("reflection model: changed=%v err=%v", changed, err)
	}
	if _, changed, err := PatchGridSampleFp32(gsTestModel(wdFloat, wdFloat16, "bilinear", "zeros")); err != nil || !changed {
		t.Fatalf("np16 grid model: changed=%v err=%v", changed, err)
	}
}
