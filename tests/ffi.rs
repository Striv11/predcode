use predcode::ffi::*;

#[test]
fn ffi_roundtrip_matches_rust_api() {
    unsafe {
        let m = pc_new(3, 8, 5, 0.05);
        assert!(!m.is_null());
        let mut native = predcode::Model::new({
            let mut c = predcode::Config::new(3, 8);
            c.seed = 5;
            c
        });
        for s in [0usize, 1, 2, 0, 1, 2, 0, 1] {
            let a = pc_observe(m, s as u32, 1);
            let b = native.observe(s, true).surprisal;
            assert_eq!(a, b);
        }
        let buf = pc_alloc_f32(3);
        assert_eq!(pc_predict(m, buf), 3);
        let p = std::slice::from_raw_parts(buf, 3).to_vec();
        assert_eq!(p, native.predict());
        pc_free_f32(buf, 3);
        pc_free(m);
    }
}

#[test]
fn ffi_rejects_bad_input() {
    unsafe {
        assert!(pc_new(1, 8, 1, 0.05).is_null());
        assert!(pc_new(4, 0, 1, 0.05).is_null());
        assert!(pc_new(4, 8, 1, f32::NAN).is_null());
        let m = pc_new(4, 8, 1, 0.05);
        assert_eq!(pc_observe(m, 4, 1), -1.0);
        assert_eq!(pc_observe(std::ptr::null_mut(), 0, 1), -1.0);
        assert_eq!(pc_predict(m, std::ptr::null_mut()), 0);
        pc_free(m);
        pc_free(std::ptr::null_mut());
    }
}
