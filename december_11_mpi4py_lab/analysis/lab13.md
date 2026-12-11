All 4 ranks open the same file output_<S>.bin with MPI.File.Open
(MODE_WRONLY | MODE_CREATE), and Set_size(0) truncates anything left from
an earlier run. Each rank then sets its view:
disp = rank*25000*8, etype = filetype = MPI.INT64_T.
So rank r sees the file as an int64 stream that starts at byte 200,000*r.
Write_all is collective: the MPI-IO layer (ROMIO/OMPIO) can merge the four
requests into large contiguous writes (two-phase I/O) instead of issuing
uncoordinated small writes. On a parallel filesystem this is what avoids the
metadata storm of file-per-process.

Readback on rank 0 with plain np.fromfile: 800,000 bytes = 100,000 int64.
The data equals the expected layout S + r*100000 + k exactly. Each 25,000
block is contiguous (+1 steps) and the whole file is strictly increasing,
with gaps of 75,001 between blocks because the rank stride is 100,000 but
only 25,000 values are written per rank. The file is deleted after
verification (os.path.exists -> False). The run is deterministic for a given
S.
