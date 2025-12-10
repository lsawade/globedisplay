! reader.f90
! Fast Fortran reader for SPECFEM unformatted binary files
! 
! Compile with f2py:
!   f2py -c reader.f90 -m fortran_reader
!
! Python usage:
!   from globedisplay.fortran import fortran_reader
!   data, ndata = fortran_reader.read_fortran_unformatted(filename, max_size)

subroutine read_fortran_unformatted(filename, max_floats, data, ndata)
    ! Read all data from a Fortran unformatted sequential file
    ! by manually handling record markers in stream mode.
    !
    ! Fortran unformatted files have structure:
    !   [4-byte marker] [data] [4-byte marker]
    ! where the markers contain the record size in bytes.
    
    implicit none
    
    ! Arguments
    character(len=*), intent(in) :: filename     ! Input file path
    integer, intent(in) :: max_floats            ! Maximum buffer size
    real, intent(out) :: data(max_floats)        ! Output data array
    integer, intent(out) :: ndata                ! Number of floats read
    
    ! f2py directives
    !f2py intent(in) filename
    !f2py intent(in) max_floats  
    !f2py intent(out) data
    !f2py intent(out) ndata
    
    ! Local variables
    integer :: ios                               ! I/O status
    integer :: ipos                              ! Current position in output array
    integer :: marker_before, marker_after       ! Record size markers
    integer :: rec_size                          ! Number of floats in record
    integer :: i                                 ! Loop counter
    
    ! Initialize
    ndata = 0
    ipos = 1
    
    ! Open file as stream to manually handle record markers
    open(unit=10, file=trim(filename), form='unformatted', &
         access='stream', status='old', iostat=ios)
    
    if (ios /= 0) return
    
    ! Read all records
    do while (ios == 0)
        ! Read leading marker (4-byte integer indicating record size in bytes)
        read(10, iostat=ios) marker_before
        if (ios /= 0) exit
        
        ! Convert bytes to number of floats
        rec_size = marker_before / 4
        
        ! Prevent buffer overflow
        if (ipos + rec_size - 1 > max_floats) then
            rec_size = max_floats - ipos + 1
        endif
        
        ! Read float data one at a time
        do i = 1, rec_size
            read(10, iostat=ios) data(ipos)
            if (ios /= 0) exit
            ipos = ipos + 1
        enddo
        
        if (ios /= 0) exit
        
        ! Read trailing marker (should match leading marker)
        read(10, iostat=ios) marker_after
        if (ios /= 0) exit
        
        ! Verify record integrity
        if (marker_before /= marker_after) then
            print *, 'Warning: Record markers mismatch in ', trim(filename)
        endif
        
        ! Update total count
        ndata = ndata + rec_size
        
        ! Stop if buffer is full
        if (ipos > max_floats) exit
    enddo
    
    close(10)
    
end subroutine read_fortran_unformatted
