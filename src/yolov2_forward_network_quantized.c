#include "additionally.h"    // some definitions from: im2col.h, blas.h, list.h, utils.h, activations.h, tree.h, layer.h, network.h
// softmax_layer.h, reorg_layer.h, route_layer.h, region_layer.h, maxpool_layer.h, convolutional_layer.h

#define GEMMCONV

//#define SSE41
//#undef AVX

#define MAX_VAL_8       127         // 7-bit (1-bit sign)
#define MAX_VAL_16      32767       // 15-bit (1-bit sign)
#define MAX_VAL_32      2147483647  // 31-bit (1-bit sign)
#define MAX_VAL_UINT_8  255

// distribution check
#define BINS 10
#define HIST_BINS 20 
#define MAX_LAYERS 35

float FIXED_MAX = 20.0f;
long long total_input_hist[MAX_LAYERS][HIST_BINS] = { 0 };
///


int const run_single_image_test = 1;

int max_abs(int src, int max_val)
{
    //if (abs(src) > abs(max_val)) src = (src > 0) ? max_val : -max_val;
    if (abs(src) > abs(max_val)) src = (src > 0) ? max_val : -max_val-1;
    return src;
}

short int max_abs_short(short int src, short int max_val)
{
    //if (abs(src) > abs(max_val)) src = (src > 0) ? max_val : -max_val;
    if (abs(src) > abs(max_val)) src = (src > 0) ? max_val : -max_val-1;
    return src;
}

// im2col.c
int8_t im2col_get_pixel_int8(int8_t *im, int height, int width, int channels,
    int row, int col, int channel, int pad)
{
    row -= pad;
    col -= pad;

    if (row < 0 || col < 0 ||
        row >= height || col >= width) return 0;
    return im[col + width*(row + height*channel)];
}

// im2col.c
//From Berkeley Vision's Caffe!
//https://github.com/BVLC/caffe/blob/master/LICENSE
void im2col_cpu_int8(int8_t* data_im,
    int channels, int height, int width,
    int ksize, int stride, int pad, int8_t* data_col)
{
    int c, h, w;
    int height_col = (height + 2 * pad - ksize) / stride + 1;
    int width_col = (width + 2 * pad - ksize) / stride + 1;

    int channels_col = channels * ksize * ksize;
    for (c = 0; c < channels_col; ++c) {
        int w_offset = c % ksize;
        int h_offset = (c / ksize) % ksize;
        int c_im = c / ksize / ksize;
        for (h = 0; h < height_col; ++h) {
            for (w = 0; w < width_col; ++w) {
                int im_row = h_offset + h * stride;
                int im_col = w_offset + w * stride;
                int col_index = (c * height_col + h) * width_col + w;
                data_col[col_index] = im2col_get_pixel_int8(data_im, height, width, channels,
                    im_row, im_col, c_im, pad);
            }
        }
    }
}

void gemm_nn_int8_int16(int M, int N, int K, int8_t ALPHA,
    int8_t *A, int lda,
    int8_t *B, int ldb,
    int16_t *C, int ldc)
{
    int32_t *c_tmp = calloc(N, sizeof(int32_t));
    int i, j, k;
    for (i = 0; i < M; ++i) {
        for (k = 0; k < K; ++k) {
            register int16_t A_PART = ALPHA*A[i*lda + k];
            //#pragma simd parallel for
            for (j = 0; j < N; ++j) {
                c_tmp[j] += A_PART*B[k*ldb + j];
            }
        }
        for (j = 0; j < N; ++j) {
            C[i*ldc + j] += max_abs(c_tmp[j], MAX_VAL_16);
            c_tmp[j] = 0;
        }
    }
    free(c_tmp);
}

void gemm_nn_int8_int32(int M, int N, int K, int8_t ALPHA,
    int8_t *A, int lda,
    int8_t *B, int ldb,
    int32_t *C, int ldc)
{
    int32_t *c_tmp = calloc(N, sizeof(int32_t));
    int i, j, k;
    for (i = 0; i < M; ++i) {
        for (k = 0; k < K; ++k) {
            register int16_t A_PART = ALPHA*A[i*lda + k];
            //#pragma simd parallel for
            for (j = 0; j < N; ++j) {
                c_tmp[j] += A_PART*B[k*ldb + j];
            }
        }
        for (j = 0; j < N; ++j) {
            C[i*ldc + j] += max_abs(c_tmp[j], MAX_VAL_32);
            c_tmp[j] = 0;
        }
    }
    free(c_tmp);
}

// 기존 gemm_nn_int8_int32를 복사하여 아래와 같이 수정
void gemm_nn_uint8_int32(int M, int N, int K, int8_t ALPHA,
    int8_t* A, int lda,
    uint8_t* B, int ldb, // 입력 B를 uint8_t로 변경
    int32_t* C, int ldc)
{
    int32_t* c_tmp = calloc(N, sizeof(int32_t));
    int i, j, k;
    for (i = 0; i < M; ++i) {
        for (k = 0; k < K; ++k) {
            // 가중치(A)는 signed, 입력(B)은 unsigned로 연산
            register int16_t A_PART = ALPHA * A[i * lda + k];
            for (j = 0; j < N; ++j) {
                // B[k*ldb + j]가 0~255로 해석되도록 함
                c_tmp[j] += A_PART * (uint8_t)B[k * ldb + j];
            }
        }
        for (j = 0; j < N; ++j) {
            C[i * ldc + j] += max_abs(c_tmp[j], MAX_VAL_32);
            c_tmp[j] = 0;
        }
    }
    free(c_tmp);
}

void forward_convolutional_layer_q(network net, layer l, network_state state)
{

    int out_h = (l.h + 2 * l.pad - l.size) / l.stride + 1;    // output_height=input_height for stride=1 and pad=1
    int out_w = (l.w + 2 * l.pad - l.size) / l.stride + 1;    // output_width=input_width for stride=1 and pad=1
    int i, j;
    int const out_size = out_h*out_w;

    typedef int32_t conv_t;    // l.output
    conv_t *output_q = calloc(l.outputs, sizeof(conv_t));

    state.input_uint8 = (uint8_t*)calloc(l.inputs, sizeof(uint8_t)); //state.input_int8 = (int8_t *)calloc(l.inputs, sizeof(int));
    int z;
    for (z = 0; z < l.inputs; ++z) {
        int16_t src = state.input[z] * l.input_quant_multiplier;        
        state.input_uint8[z] = max_abs(src, MAX_VAL_UINT_8);    //state.input_int8[z] = max_abs(src, MAX_VAL_8);
    }

    //////////////////////// input distribution
    // forward_convolutional_layer_q 함수 내부에 삽입
    //int hist[BINS] = { 0 };
    //float xmin = 0, xmax = 0;

    //// 1. 먼저 전체 범위를 파악 (기존 코드 활용)
    //for (int i = 0; i < l.inputs; i++) {
    //    if (state.input[i] < xmin) xmin = state.input[i];
    //    if (state.input[i] > xmax) xmax = state.input[i];
    //}

    //// 2. 구간별 빈도 계산
    //float step = (xmax - xmin) / BINS;
    //for (int i = 0; i < l.inputs; i++) {
    //    int bin = (int)((state.input[i] - xmin) / step);
    //    if (bin >= BINS) bin = BINS - 1;
    //    if (bin < 0) bin = 0;
    //    hist[bin]++;
    //}

    //// 3. 결과 출력
    //printf("\nCONV%d Input Distribution [%f ~ %f]:\n", state.index, xmin, xmax);
    //for (int i = 0; i < BINS; i++) {
    //    printf("  Bin %d (%.3f ~ %.3f): %d\n", i, xmin + i * step, xmin + (i + 1) * step, hist[i]);
    //}
    ///////////////////////

    float step = FIXED_MAX / HIST_BINS;
    for (int i = 0; i < l.inputs; i++) {
        float val = state.input[i];
        int bin = (int)(val / step);

        if (bin >= HIST_BINS) bin = HIST_BINS - 1;
        total_input_hist[state.index][bin]++;
    }

    //// Profiling range
    ////{{{{
    //float xmin = 0, xmax = 0, qmin = 0, qmax = 0;
    //for (int i = 0; i < l.inputs; i++) {
    //    xmin = (xmin > state.input[i]) ? state.input[i] : xmin;
    //    xmax = (xmax < state.input[i]) ? state.input[i] : xmax;
    //    qmin = (qmin > state.input_uint8[i]) ? state.input_uint8[i] : qmin;
    //    qmax = (qmax < state.input_uint8[i]) ? state.input_uint8[i] : qmax;
    //}
    //fprintf(stderr, "(%.2f %.2f)  (%.0f %.0f) \n", xmin, xmax, qmin, qmax);
    ////}}}
    
    // Write data for the HW verification
    //{{{
    if (run_single_image_test) {
        // Input Feature Map (IFM)
        char file_input_femap[100];
        snprintf(file_input_femap, sizeof(file_input_femap), "C:/skeleton/bin/log_feamap/CONV%02d_input.hex", state.index);
        FILE* fp = fopen(file_input_femap, "w");
    
        // Data Format: [Channel, Width, Height]        
        for (int chn = 0; chn < l.c; chn++) {               // IFM: Channel/index of an feature map
            for (int idx = 0; idx < l.h * l.w; idx++) {     // IFM: Pixel index in ONE feature map            
                int i = chn * l.h * l.w + idx;              // IFM: Pixel index 
                uint8_t pixel = state.input_uint8[i];
                fprintf(fp, "%02x\n", pixel);
            }
        }
        if (fp) fclose(fp);
    }
    //}}}

    // Convolution
    int m = l.n;
    int k = l.size*l.size*l.c;
    int n = out_h*out_w;
    int8_t *a = l.weights_int8;    
    uint8_t* b = (uint8_t*)state.workspace; //int8_t *b = (int8_t *)state.workspace;
    conv_t *c = output_q;    // int32_t

    // Use GEMM (as part of BLAS)
    im2col_cpu_int8(state.input_uint8, l.c, l.h, l.w, l.size, l.stride, l.pad, b);

    int t;    // multi-thread gemm
    #pragma omp parallel for
    for (t = 0; t < m; ++t) {
        gemm_nn_uint8_int32(1, n, k, 1, a + t*k, k, b, n, c + t*n, n);
    }    
    free(state.input_uint8);    //free(state.input_int8);

    // Bias addition
    int fil;
    for (fil = 0; fil < l.n; ++fil) {
        for (j = 0; j < out_size; ++j) {
            output_q[fil*out_size + j] = output_q[fil*out_size + j] + l.biases_quant[fil];
        }
    }

    // Activation
    if (l.activation == RELU) {
        for (i = 0; i < l.n * out_size; ++i) {
            output_q[i] = (output_q[i] > 0) ? output_q[i] : 0;
        }
    }

    // De-scaling or De-quantization
    float ALPHA1 = 1 / (l.input_quant_multiplier * l.weights_quant_multiplier);
    for (i = 0; i < l.outputs; ++i) {
        l.output[i] = output_q[i] * ALPHA1;
    }

    
    // Write data for the HW verification
    //{{{
    if (run_single_image_test) {
        // Output Feature Map (OFM)
        int z;
        int next_input_quant_multiplier = 1;
        for (z = state.index + 1; z < net.n; ++z) {
            if (net.layers[z].type == CONVOLUTIONAL) {
                next_input_quant_multiplier = net.layers[z].input_quant_multiplier;
                break;
            }
        }
        char file_output_femap[100];
        snprintf(file_output_femap, sizeof(file_output_femap), "C:/skeleton/bin/log_feamap/CONV%02d_output.hex", state.index);
        FILE* fp = fopen(file_output_femap, "w");    
        // Data Format: [Channel, Width, Height]
        for (int chn = 0; chn < l.n; chn++) {           // OFM: Channel/index of an feature map
            for (int idx = 0; idx < out_size; idx++) {  // OFM: Pixel index in ONE feature map            
                int i = chn * out_size + idx;           // OFM: Pixel index
                int16_t src = l.output[i] * next_input_quant_multiplier;
                uint8_t pixel = max_abs(src, MAX_VAL_UINT_8);
                fprintf(fp, "%02x\n", pixel);
            }
        }
        if (fp) fclose(fp);
    }
    //}}}
    free(output_q);
}

void yolov2_forward_network_q(network net, network_state state)
{
    state.workspace = net.workspace;
    int i;
    for (i = 0; i < net.n; ++i) {
        state.index = i;
        layer l = net.layers[i];

        if (l.type == CONVOLUTIONAL) {
            forward_convolutional_layer_q(net, l, state);
        }
        else if (l.type == MAXPOOL) {
            forward_maxpool_layer_cpu(l, state);
        }
        else if (l.type == ROUTE) {
            forward_route_layer_cpu(l, state);
        }
        else if (l.type == REORG) {
            forward_reorg_layer_cpu(l, state);
        }
        else if (l.type == UPSAMPLE) {
            forward_upsample_layer_cpu(l, state);
        }
        else if (l.type == SHORTCUT) {
            forward_shortcut_layer_cpu(l, state);
        }
        else if (l.type == YOLO) {
            forward_yolo_layer_cpu(l, state);
        }
        else if (l.type == REGION) {
            forward_region_layer_cpu(l, state);
        }
        else {
            printf("\n layer: %d \n", l.type);
        }
        state.input = l.output;
    }
}

// Save input data distribution as CSV file
void save_total_hist_csv() {
    FILE* fp = fopen("C:/skeleton/bin/total_input_distribution.csv", "w");
    if (!fp) return;

    // 헤더 작성
    fprintf(fp, "Layer");
    for (int i = 0; i < HIST_BINS; i++) {
        fprintf(fp, ",Bin_%.2f_to_%.2f", (FIXED_MAX / HIST_BINS) * i, (FIXED_MAX / HIST_BINS) * (i + 1));
    }
    fprintf(fp, "\n");

    // 데이터 작성
    for (int i = 0; i < MAX_LAYERS; i++) {
        // 데이터가 하나라도 쌓인 레이어만 기록
        long long sum = 0;
        for (int j = 0; j < HIST_BINS; j++) sum += total_input_hist[i][j];
        if (sum == 0) continue;

        fprintf(fp, "CONV%d", i);
        for (int j = 0; j < HIST_BINS; j++) {
            fprintf(fp, ",%lld", total_input_hist[i][j]);
        }
        fprintf(fp, "\n");
    }
    fclose(fp);
    printf("\n[Success] Total input distribution saved to CSV.\n");
}

// detect on CPU
float *network_predict_quantized(network net, float *input)
{
    network_state state;
    state.net = net;
    state.index = 0;
    state.input = input;
    state.truth = 0;
    state.train = 0;
    state.delta = 0;

    yolov2_forward_network_q(net, state);       // network on CPU
                                                //float *out = get_network_output(net);
    int i;
    for (i = net.n - 1; i > 0; --i) if (net.layers[i].type != COST) break;
    return net.layers[i].output;
}

/* Quantization-related */

void do_quantization(network net) {
    int counter = 0;

    int j;
	//Dummy weight_quantization 
	#define TOTAL_CALIB_LAYER 11
	// TODO
	//{{{		
	float weight_quant_multiplier[TOTAL_CALIB_LAYER] = {
      16,	  //conv 0
      256,     //conv 2
      256,     //conv 4
      256,     //conv 6
      128,     //conv 8
      512,     //conv 10
      256,     //conv 12
      256,     //conv 13
      256,     //conv 14
      64,     //conv 17
      64};    //conv 20
	
    float input_quant_multiplier[TOTAL_CALIB_LAYER] = {
     256,	  //conv 0
      16,     //conv 2
      32,     //conv 4
      32,     //conv 6
      64,     //conv 8
      32,     //conv 10     -> can increase to 32
      32,     //conv 12
      32,     //conv 13
      32,     //conv 14
      64,     //conv 17
      32};    //conv 20

	printf("Multipler    Input    Weight    Bias\n");
    for (j = 0; j < net.n; ++j) {
        layer *l = &net.layers[j];

        /*
        TODO: implement quantization 
        The implementation given below is a naive version of per-network quantization; implement your own quantization that minimizes the mAP degradation
        */

        //printf("\n");
        if (l->type == CONVOLUTIONAL) { // Quantize conv layer only            
            size_t const filter_size = l->size*l->size*l->c;

            int i, fil;

            // Quantized Parameters
			//{{{
				// Input feature map
				l->input_quant_multiplier   = (counter < TOTAL_CALIB_LAYER) ? input_quant_multiplier [counter] : 16;
				
				// Weight
				l->weights_quant_multiplier = (counter < TOTAL_CALIB_LAYER) ? weight_quant_multiplier[counter] : 16;
				
				++counter;
			//}}}	
            
            ///////////////////////////// weight distribution 
            // do_quantization 함수 내부, 가중치 양자화 루프 직전에 삽입
            float w_min = 0, w_max = 0;
            for (i = 0; i < l->n * filter_size; ++i) {
                if (l->weights[i] < w_min) w_min = l->weights[i];
                if (l->weights[i] > w_max) w_max = l->weights[i];
            }

            int w_hist[BINS] = { 0 };
            float w_step = (w_max - w_min) / BINS;
            for (i = 0; i < l->n * filter_size; ++i) {
                int bin = (int)((l->weights[i] - w_min) / w_step);
                if (bin >= BINS) bin = BINS - 1;
                w_hist[bin]++;
            }

            printf("CONV%d Weight Distribution [%f ~ %f]:\n", j, w_min, w_max);
            for (int i = 0; i < BINS; i++) {
                printf("  Bin %d: %d\n", i, w_hist[i]);
            }
            //////////////////////////// weight distribution

            // Weight Quantization
			for (fil = 0; fil < l->n; ++fil) {          // 
                for (i = 0; i < filter_size; ++i) {
                    float w = l->weights[fil*filter_size + i] * l->weights_quant_multiplier; // Scale
                    l->weights_int8[fil*filter_size + i] = max_abs(w, MAX_VAL_8); // Clip
                }
            }

            /////////////////////// bias distribution
            
            float b_min = 0, b_max = 0;
            // 1. 편향의 전체 범위 파악
            for (int k = 0; k < l->n; ++k) {
                if (l->biases[k] < b_min) b_min = l->biases[k];
                if (l->biases[k] > b_max) b_max = l->biases[k];
            }

            // 2. 히스토그램 계산
            int b_hist[10] = { 0 };
            float b_step = (b_max - b_min) / 10;
            if (b_step == 0) b_step = 1.0f; // 모든 값이 같을 경우 대비

            for (int k = 0; k < l->n; ++k) {
                int bin = (int)((l->biases[k] - b_min) / b_step);
                if (bin >= 10) bin = 9;
                if (bin < 0) bin = 0;
                b_hist[bin]++;
            }

            // 3. 결과 출력
            printf("CONV%d Bias float Range: [%f ~ %f]\n", j, b_min, b_max);
            // 현재 설정된 multiplier를 곱했을 때 int16 범위를 넘는지 미리 계산
            float current_b_mult = l->input_quant_multiplier * l->weights_quant_multiplier;
            float expected_max = b_max * current_b_mult;
            float expected_min = b_min * current_b_mult;

            printf("  -> Expected int16 Range: [%.1f ~ %.1f] (Limit: +/- 32767)\n", expected_min, expected_max);
            if (fabs(expected_max) > 32767 || fabs(expected_min) > 32767) {
                printf("  !! WARNING: Bias overflow detected in CONV%d !!\n", j);
            }
            
            /////////////////////// bias distribution



            // Bias Quantization
            float biases_multiplier = (l->weights_quant_multiplier * l->input_quant_multiplier);
            for (fil = 0; fil < l->n; ++fil) {
                float b = l->biases[fil] * biases_multiplier; // Scale
                l->biases_quant[fil] = max_abs(b, MAX_VAL_16); // Clip
            }

            //printf(" CONV%d multipliers: input %g, weights %g, bias %g \n", j, l->input_quant_multiplier, l->weights_quant_multiplier, biases_multiplier);
			printf(" CONV%d: \t%g \t%g \t%g \n", j, l->input_quant_multiplier, l->weights_quant_multiplier, biases_multiplier);
        }
        else {
            //printf(" No quantization for layer %d (layer type: %d) \n", j, l->type);
        }
    }
}

void save_quantized_model(network net) {
    int j;
    for (j = 0; j < net.n; ++j) {
        layer* l = &net.layers[j];
        if (l->type == CONVOLUTIONAL) {            
            size_t filter_size = l->size * l->size * l->c;            
            
            printf(" Saving quantized weights, bias, and scale for CONV%02d \n", j);

            char weightfile [100];            
            char biasfile   [100];
            char scalefile  [100];

            sprintf(weightfile  , "C:/skeleton/bin//log_param/CONV%02d_param_weight.hex", j);
            sprintf(biasfile    , "C:/skeleton/bin//log_param/CONV%02d_param_biases.hex", j);
            sprintf(scalefile   , "C:/skeleton/bin//log_param/CONV%02d_param_scales.hex", j);
            FILE* fp_w = fopen(weightfile, "w");
            FILE* fp_b = fopen(biasfile, "w");
            FILE* fp_s = fopen(scalefile, "w");
            
            int f;            
            for (f = 0; f < l->n; f++) {    // Out_channel
                // Weights
                //{{{
                for (int i = 0; i < filter_size; ++i) {     // Filter size
                    int w_index = f * filter_size + i;
                    fprintf(fp_w, "%02x\n", (uint8_t) l->weights_int8[w_index]);
                }                
                //}}}
                
                // Biases
                //{{{
                fprintf(fp_b, "%04x\n", (uint16_t) l->biases_quant[f]);
                //}}}
                
                // Dequantization or Scaling                
                //{{{
                // Find the input quantization factor for the next CONV layer
                int next_input_quant_multiplier = 1;
                for (int z = l->index+ 1; z < net.n; ++z) {
                    if (net.layers[z].type == CONVOLUTIONAL) {
                        next_input_quant_multiplier = net.layers[z].input_quant_multiplier;
                        break;
                    }
                }                

                int scale = (l->input_quant_multiplier * l->weights_quant_multiplier) / next_input_quant_multiplier;
                fprintf(fp_s, "%04x\n", (uint16_t) scale);
                //}}}
            }

            fclose(fp_w);
            fclose(fp_b);
            fclose(fp_s);
        }
    }
}
