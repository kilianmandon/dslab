import prepare_exam
import score_exams

def main():
    prepare_exam.main(["--config", "examples/ac_praktikum_ws23/exam_config.json"])
    score_exams.main(["--config", "examples/ac_praktikum_ws23/exam_config.json"])
    

if __name__=='__main__':
    main()